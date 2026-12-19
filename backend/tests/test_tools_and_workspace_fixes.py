"""Regression tests for workspace junctions/3-way-merge, run_checks, PYTHONPATH, and symbol search."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.context.search import CodeSearchEngine
from app.schemas.approval import FileOperationResult, OperationType
from app.security.approval_manager import ApprovalManager
from app.swarm import workspace_manager as wm
from app.swarm.workspace_manager import (
    SwarmWorkspaceManager,
    _is_link_or_junction,
    _safe_rmtree,
    _snapshot_tree,
    _three_way_merge,
)
from app.tools.registry import ToolRegistry


@pytest.mark.asyncio
async def test_workspace_links_node_modules_and_cleanup_preserves_real_target(tmp_path: Path):
    main = tmp_path / "repo"
    (main / "frontend" / "src").mkdir(parents=True)
    (main / "frontend" / "src" / "App.tsx").write_text("export default function App() { return null; }\n", encoding="utf-8")
    real_pkg = main / "frontend" / "node_modules" / "vite"
    real_pkg.mkdir(parents=True)
    sentinel = real_pkg / "index.js"
    sentinel.write_text("module.exports = 'KEEP_ME';\n", encoding="utf-8")

    ws_mgr = SwarmWorkspaceManager(main, "sw_nm")
    handle = ws_mgr.create_workspace("worker-fe", mode="branch")

    linked_nm = handle.path / "frontend" / "node_modules"
    # If OS/sandbox allowed creating the junction/symlink, verify live resolution & isolation;
    # if disallowed by OS sandbox privilege, verify no broken/empty directory was left behind.
    if _is_link_or_junction(linked_nm):
        assert (linked_nm / "vite" / "index.js").read_text(encoding="utf-8") == "module.exports = 'KEEP_ME';\n"
        # Snapshot & diff must never walk into node_modules
        assert not any("node_modules" in k for k in handle.base_hashes)
        assert ws_mgr.diff_workspace("worker-fe") == []
    else:
        assert not linked_nm.exists()

    ws_mgr.cleanup_workspace("worker-fe")
    assert not handle.path.exists()
    # Real main node_modules MUST remain 100% untouched
    assert sentinel.exists()
    assert sentinel.read_text(encoding="utf-8") == "module.exports = 'KEEP_ME';\n"


def test_reparse_point_detection_snapshot_skip_and_safe_unlink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    real_nm = tmp_path / "real_node_modules"
    real_nm.mkdir()
    real_file = real_nm / "secret.js"
    real_file.write_text("KEEP\n", encoding="utf-8")

    worker_dir = tmp_path / "worker"
    (worker_dir / "frontend").mkdir(parents=True)
    (worker_dir / "frontend" / "app.ts").write_text("export const x = 1;\n", encoding="utf-8")
    fake_junction = worker_dir / "frontend" / "node_modules"
    fake_junction.mkdir()
    # Simulate an entry inside if it were ever traversed (it must NOT be!)
    (fake_junction / "inside.js").write_text("DANGER\n", encoding="utf-8")

    orig_lstat = os.lstat

    def fake_lstat(path, *args, **kwargs):
        st = orig_lstat(path, *args, **kwargs)
        if Path(path) == fake_junction:
            return SimpleNamespace(st_file_attributes=0x400, st_mode=st.st_mode)
        return st

    monkeypatch.setattr(os, "lstat", fake_lstat)
    assert _is_link_or_junction(fake_junction) is True

    # Snapshot must skip the reparse point completely
    snap = _snapshot_tree(worker_dir)
    assert "frontend/app.ts" in snap
    assert not any("node_modules" in k for k in snap)

    # _safe_rmtree must unlink via _unlink_link_or_junction without descending into fake_junction
    unlinked: list[Path] = []

    def spy_unlink(p: Path):
        unlinked.append(p)
        # Empty fake_junction so shutil.rmtree can finish cleanup in this simulated test
        for child in list(p.iterdir()):
            child.unlink()
        os.rmdir(p)

    monkeypatch.setattr(wm, "_unlink_link_or_junction", spy_unlink)
    _safe_rmtree(worker_dir)

    assert unlinked == [fake_junction]
    assert not worker_dir.exists()
    assert real_file.read_text(encoding="utf-8") == "KEEP\n"


@pytest.mark.asyncio
async def test_land_workspace_three_way_merges_non_overlapping_stale_base(tmp_path: Path):
    ws = tmp_path / "repo"
    ws.mkdir()
    base_text = (
        "def top():\n"
        "    return 1\n"
        "\n"
        "def middle():\n"
        "    return 0\n"
        "\n"
        "def bottom():\n"
        "    return 2\n"
    )
    (ws / "service.py").write_text(base_text, encoding="utf-8")

    ws_mgr = SwarmWorkspaceManager(ws, "sw_merge")
    handle = ws_mgr.create_workspace("worker-1", mode="share")

    # Main updates top() while worker updates bottom()
    (ws / "service.py").write_text(base_text.replace("return 1", "return 100"), encoding="utf-8")
    (handle.path / "service.py").write_text(base_text.replace("return 2", "return 200"), encoding="utf-8")

    changes = ws_mgr.diff_workspace("worker-1")
    assert len(changes) == 1
    ch = changes[0]
    assert ch.conflict is False
    assert ch.stale_base_merged is True
    assert "return 100" in ch.proposed_content
    assert "return 200" in ch.proposed_content

    res = await ws_mgr.land_workspace("worker-1", ApprovalManager(), auto_approve=True)
    assert res.landed_files == ["service.py"]
    assert res.conflict_files == []
    assert res.errors == []

    final_text = (ws / "service.py").read_text(encoding="utf-8")
    assert "return 100" in final_text
    assert "return 200" in final_text
    ws_mgr.cleanup_all()


@pytest.mark.asyncio
async def test_land_workspace_flags_stale_base_conflict_and_skips_temp_probes(tmp_path: Path):
    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / "service.py").write_text("def run():\n    return 1\n", encoding="utf-8")

    ws_mgr = SwarmWorkspaceManager(ws, "sw_stale")
    handle = ws_mgr.create_workspace("worker-stale", mode="branch")

    # Main and worker modify the exact same line -> overlapping conflict
    (ws / "service.py").write_text("def run():\n    return 99\n", encoding="utf-8")
    (handle.path / "service.py").write_text("def run():\n    return 2\n", encoding="utf-8")
    # Worker also leaves temporary probe scripts behind
    (handle.path / "_tmp_smoke.py").write_text("print('smoke')\n", encoding="utf-8")
    (handle.path / "_probe_api.py").write_text("print('probe')\n", encoding="utf-8")

    changes = {c.relative_path: c for c in ws_mgr.diff_workspace("worker-stale")}
    assert changes["service.py"].conflict is True
    assert "stale base" in changes["service.py"].conflict_reason

    res = await ws_mgr.land_workspace("worker-stale", ApprovalManager(), auto_approve=True)
    assert "service.py" in res.conflict_files
    assert res.landed_files == []
    assert set(res.rejected_files) == {"_tmp_smoke.py", "_probe_api.py"}
    assert any("conflicting" in e.lower() and "stale base" in e.lower() for e in res.errors)
    assert (ws / "service.py").read_text(encoding="utf-8") == "def run():\n    return 99\n"
    assert not (ws / "_tmp_smoke.py").exists()
    assert not (ws / "_probe_api.py").exists()
    ws_mgr.cleanup_all()


def test_three_way_merge_overlap_vs_disjoint():
    base = "a\nb\nc\nd\n"
    assert _three_way_merge(base, "a1\nb\nc\nd\n", "a\nb\nc\nd1\n") == (True, "a1\nb\nc\nd1\n")
    assert _three_way_merge(base, "a1\nb\nc\nd\n", "a2\nb\nc\nd\n") == (False, "")


@pytest.mark.asyncio
async def test_run_checks_py_compile_dir_and_non_py_rejection(tmp_path: Path):
    pkg = tmp_path / "pkg"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "good.py").write_text("x = 1\n", encoding="utf-8")
    (pkg / "sub" / "ok.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "frontend").mkdir()
    (tmp_path / "frontend" / "App.tsx").write_text("export const A = 1;\n", encoding="utf-8")

    registry = ToolRegistry(tmp_path, ApprovalManager(), approval_mode="turbo")

    # Directory target must use compileall and succeed (no PermissionError)
    dir_res = await registry.execute_tool("run_checks", {"tool": "py_compile", "target": "pkg"})
    assert dir_res.success is True

    # Non-.py file must fail immediately with helpful message
    tsx_res = await registry.execute_tool("run_checks", {"tool": "py_compile", "target": "frontend/App.tsx"})
    assert tsx_res.success is False
    assert "py_compile only checks .py files or Python directories" in (tsx_res.error or "")

    # Broken .py file inside directory must fail via compileall
    (pkg / "bad.py").write_text("def broken(:\n", encoding="utf-8")
    bad_dir_res = await registry.execute_tool("run_checks", {"tool": "py_compile", "target": "pkg"})
    assert bad_dir_res.success is False


@pytest.mark.asyncio
async def test_run_checks_tsc_falls_back_to_main_workspace_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    main = tmp_path / "main"
    worker = tmp_path / "main" / ".localforge" / "swarms" / "sw1" / "worker-ui"

    # Main has frontend/node_modules/.bin/tsc(.cmd)
    main_bin = main / "frontend" / "node_modules" / ".bin"
    main_bin.mkdir(parents=True)
    bin_name = "tsc.cmd" if os.name == "nt" else "tsc"
    (main_bin / bin_name).write_text("echo tsc\n", encoding="utf-8")

    # Worker has frontend/tsconfig.json and src/App.tsx, but NO node_modules
    (worker / "frontend" / "src").mkdir(parents=True)
    (worker / "frontend" / "tsconfig.json").write_text("{}\n", encoding="utf-8")
    (worker / "frontend" / "src" / "App.tsx").write_text("export const App = () => null;\n", encoding="utf-8")

    registry = ToolRegistry(
        worker,
        ApprovalManager(),
        approval_mode="turbo",
        isolated_workspace=True,
        main_workspace_root=main,
    )

    seen_cmds: list[str] = []

    async def fake_propose(command, description=None, operation_type=OperationType.EXECUTE_COMMAND, require_approval=True):
        seen_cmds.append(command)
        return (
            FileOperationResult(
                success=True,
                operation=operation_type,
                file_path="",
                relative_path=command,
                message="ok",
            ),
            None,
        )

    monkeypatch.setattr(registry.command_runner, "propose_command", fake_propose)

    res_dir = await registry.execute_tool("run_checks", {"tool": "tsc", "target": "frontend"})
    assert res_dir.success is True
    assert str(main_bin / bin_name) in seen_cmds[0]
    assert '-p "frontend/tsconfig.json"' in seen_cmds[0]
    assert "--noEmit" in seen_cmds[0]

    # File target inside frontend/src also walks up to frontend/tsconfig.json and finds main's tsc
    res_file = await registry.execute_tool("run_checks", {"tool": "tsc", "target": "frontend/src/App.tsx"})
    assert res_file.success is True
    assert str(main_bin / bin_name) in seen_cmds[1]
    assert '-p "frontend/tsconfig.json"' in seen_cmds[1]

    # Inferred main_workspace_root when omitted for .localforge/swarms/<id>/<worker>
    inferred_registry = ToolRegistry(worker, ApprovalManager(), approval_mode="turbo", isolated_workspace=True)
    monkeypatch.setattr(inferred_registry.command_runner, "propose_command", fake_propose)
    res_inferred = await inferred_registry.execute_tool("run_checks", {"tool": "tsc", "target": "frontend"})
    assert res_inferred.success is True
    assert str(main_bin / bin_name) in seen_cmds[2]


@pytest.mark.asyncio
async def test_run_python_file_sets_pythonpath_for_backend_app_layout(tmp_path: Path):
    (tmp_path / "backend" / "app").mkdir(parents=True)
    (tmp_path / "backend" / "app" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "backend" / "app" / "helper.py").write_text("VALUE = 'IMPORTED_FROM_APP'\n", encoding="utf-8")
    (tmp_path / "backend" / "run_inside_backend.py").write_text(
        "from app.helper import VALUE\nprint(VALUE)\n",
        encoding="utf-8",
    )
    (tmp_path / "run_from_root.py").write_text(
        "from app.helper import VALUE\nprint(VALUE)\n",
        encoding="utf-8",
    )

    registry = ToolRegistry(tmp_path, ApprovalManager(), approval_mode="turbo")

    res_backend = await registry.execute_tool("run_python_file", {"path": "backend/run_inside_backend.py"})
    assert res_backend.success is True
    assert "IMPORTED_FROM_APP" in res_backend.output

    res_root = await registry.execute_tool("run_python_file", {"path": "run_from_root.py"})
    assert res_root.success is True
    assert "IMPORTED_FROM_APP" in res_root.output


def test_search_symbols_strips_prefixes_and_matches_ts_js_declarations(tmp_path: Path):
    (tmp_path / "service.py").write_text(
        "class DeepDiveService:\n"
        "    pass\n\n"
        "def build_deep_dive(x: int) -> int:\n"
        "    return x\n\n"
        "async def fetch_deep_dive() -> None:\n"
        "    return None\n",
        encoding="utf-8",
    )
    (tmp_path / "deepdive.ts").write_text(
        "export interface DeepDiveResponse {\n"
        "  total: number;\n"
        "}\n\n"
        "export type ActiveTab = 'summary' | 'raw';\n\n"
        "export enum FilterMode {\n"
        "  ALL = 'all',\n"
        "}\n\n"
        "export default function DeepDiveView() {\n"
        "  return null;\n"
        "}\n\n"
        "export const getDeepDive = async () => ({ total: 0 });\n\n"
        "export const api = {\n"
        "  fetchMetrics: async (id: string) => id,\n"
        "};\n\n"
        "class Panel {\n"
        "  public async renderPanel<T>(items: T[]) {\n"
        "    return items;\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )

    engine = CodeSearchEngine(tmp_path)

    for q in [
        "def build_deep_dive",
        "async def fetch_deep_dive",
        "class DeepDiveService",
        "interface DeepDiveResponse",
        "DeepDiveResponse",
        "type ActiveTab",
        "ActiveTab",
        "enum FilterMode",
        "FilterMode",
        "export default function DeepDiveView",
        "DeepDiveView",
        "export const getDeepDive",
        "getDeepDive",
        "fetchMetrics",
        "renderPanel",
    ]:
        res = engine.search(q, search_type="symbol")
        assert res.total_matches >= 1, f"Expected symbol match for query {q!r}"
