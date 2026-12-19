"""Black-box regression tests for Orchestrator Gen2 contracts C1-C7."""
from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from app.config.settings import Settings
from app.config.telemetry import get_memory_stats
from app.context.context_builder import CompactContextBuilder
from app.context.scanner import DEFAULT_IGNORE_DIRS, WorkspaceScanner, get_cached_project_summary
from app.context.search import CodeSearchEngine
from app.database.sqlite_store import SQLiteStore
from app.execution.command_runner import CommandRunner
from app.llm.base import StreamDelta, TokenUsage
from app.llm.providers import OpenAICompatibleProvider
from app.llm.router import LLMRouter
from app.memory.session_manager import SessionManager
from app.orchestrator.concurrency import SwarmConcurrencyManager, swarm_concurrency
from app.orchestrator.tool_loop import ToolLoop
from app.schemas.approval import OperationType
from app.security.approval_manager import ApprovalManager
from app.security.approval_policy import is_temp_probe_path, should_require_approval
from app.swarm import SwarmBoard, SwarmCoordinator
from app.swarm.orchestrator import _check_result_key, _normalize_check_target, _reconcile_check_result
from app.swarm.workspace_manager import SwarmWorkspaceManager
from app.tools.file_ops import FileTools
from app.tools.registry import ToolRegistry


def _parse_sse(chunks: list[str]) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for raw in "".join(chunks).strip().split("\n\n"):
        if not raw.strip():
            continue
        ev_type = ""
        payload: dict[str, Any] = {}
        for line in raw.splitlines():
            if line.startswith("event:"):
                ev_type = line[6:].strip()
            elif line.startswith("data:"):
                payload = json.loads(line[5:].strip())
        if ev_type:
            events.append((ev_type, payload))
    return events


# ---------------------------------------------------------------------------
# C1: Context Scanner, Symbol Search & CompactContextBuilder
# ---------------------------------------------------------------------------


def test_c1_localforge_excluded_from_scanner_and_search(tmp_path: Path):
    assert ".localforge" in DEFAULT_IGNORE_DIRS

    (tmp_path / "app.py").write_text("REAL_APP_FLAG = True\n", encoding="utf-8")
    lf_dir = tmp_path / ".localforge" / "swarms" / "sw_old" / "worker"
    lf_dir.mkdir(parents=True)
    (lf_dir / "board.md").write_text("stale swarm board log\n", encoding="utf-8")
    (lf_dir / "ghost.py").write_text("GHOST_LOCALFORGE_SYMBOL = 999\n", encoding="utf-8")

    summary = WorkspaceScanner(tmp_path).scan()
    assert summary.total_files_scanned == 1
    assert ".localforge" not in summary.structure_tree
    assert "board.md" not in summary.structure_tree

    engine = CodeSearchEngine(tmp_path)
    for stype, query in [
        ("text", "GHOST_LOCALFORGE_SYMBOL"),
        ("symbol", "GHOST_LOCALFORGE_SYMBOL"),
        ("filename", "board.md"),
        ("filename", "ghost.py"),
    ]:
        res = engine.search(query, search_type=stype)
        assert res.total_matches == 0, f"Expected .localforge ignored for {stype}:{query}"


def test_c1_symbol_search_finds_python_constants_and_annotated_assignments(tmp_path: Path):
    (tmp_path / "constants.py").write_text(
        "MICRO_TX_THRESHOLD_PAISE = 20_000\n"
        "MAX_RETRIES: int = 3\n"
        "class Config:\n"
        "    DEFAULT_TIMEOUT: float = 5.0\n\n"
        "def compute_fee(amount: int) -> int:\n"
        "    return amount\n",
        encoding="utf-8",
    )
    (tmp_path / "widget.ts").write_text(
        "export interface WidgetProps { id: string }\n"
        "export const DEFAULT_WIDGET_LIMIT = 10;\n",
        encoding="utf-8",
    )

    engine = CodeSearchEngine(tmp_path)
    for symbol in [
        "MICRO_TX_THRESHOLD_PAISE",
        "MAX_RETRIES",
        "DEFAULT_TIMEOUT",
        "compute_fee",
        "Config",
        "WidgetProps",
        "DEFAULT_WIDGET_LIMIT",
    ]:
        res = engine.search(symbol, search_type="symbol")
        assert res.total_matches >= 1, f"Expected symbol match for {symbol!r}"


def test_c1_compact_context_builder_includes_entrypoints_within_budget(tmp_path: Path):
    (tmp_path / "src").mkdir()
    for i in range(60):
        (tmp_path / "src" / f"module_{i:02d}.py").write_text(f"VAL_{i} = {i}\n", encoding="utf-8")

    entry = tmp_path / "backend" / "app" / "main.py"
    entry.parent.mkdir(parents=True)
    entry.write_text(
        "\n".join(f"ROUTE_{i} = '/api/v1/item_{i}'  # padding comment for size" for i in range(130)) + "\n",
        encoding="utf-8",
    )

    builder = CompactContextBuilder(tmp_path)
    res = builder.build_context("Modify backend/app/main.py to add health check", max_tokens=1500)

    assert "WORKSPACE OVERVIEW" in res.context_text
    assert "backend/app/main.py" in res.referenced_files
    assert len(res.context_text) <= 1500 * 4
    assert res.estimated_tokens <= 1500


# ---------------------------------------------------------------------------
# C2: Subprocess Environment & Python Executable Discovery
# ---------------------------------------------------------------------------


def test_c2_build_safe_env_strips_provider_secrets_keeps_benign(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    secret_vars = {
        "DEEPSEEK_API_KEY": "sk-ds-secret",
        "GEMINI_API_KEY": "gm-secret",
        "OPENROUTER_API_KEY": "or-secret",
        "OPENAI_API_KEY": "sk-oa-secret",
        "ANTHROPIC_API_KEY": "sk-ant-secret",
        "CUSTOM_PROVIDER_API_KEY": "custom-secret",
        "SERVICE_SECRET_KEY": "svc-secret",
        "OAUTH_ACCESS_TOKEN": "tok-secret",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "GITHUB_TOKEN": "ghp-secret",
    }
    benign_vars = {
        "PYTHONPATH": str(tmp_path),
        "VIRTUAL_ENV": str(tmp_path / ".venv"),
        "LOCALFORGE_BENIGN_TEST_VAR": "keep_me",
    }
    for k, v in {**secret_vars, **benign_vars}.items():
        monkeypatch.setenv(k, v)

    env = CommandRunner(tmp_path)._build_safe_env()

    for k in secret_vars:
        assert k not in env, f"Expected {k} to be stripped from subprocess env"
    assert "PATH" in env or "Path" in env
    for k, v in benign_vars.items():
        assert env.get(k) == v


def test_c2_get_python_executable_checks_backend_venv_and_main_fallback(tmp_path: Path):
    main_ws = tmp_path / "repo"
    py_win = main_ws / "backend" / ".venv" / "Scripts" / "python.exe"
    py_posix = main_ws / "backend" / ".venv" / "bin" / "python"
    py_win.parent.mkdir(parents=True, exist_ok=True)
    py_posix.parent.mkdir(parents=True, exist_ok=True)
    py_win.write_text("", encoding="utf-8")
    py_posix.write_text("", encoding="utf-8")

    expected = str(py_win if os.name == "nt" else py_posix)

    # 1. Monorepo root discovers backend/.venv
    assert CommandRunner(main_ws).get_python_executable() == expected

    # 2. Isolated worker workspace discovers main's backend/.venv via explicit main_workspace_root
    worker_ws = main_ws / ".localforge" / "swarms" / "sw_123" / "worker-a"
    worker_ws.mkdir(parents=True)
    assert CommandRunner(worker_ws, main_workspace_root=main_ws).get_python_executable() == expected

    # 3. Isolated worker workspace infers main root from .localforge/swarms/<id>/<worker>
    assert CommandRunner(worker_ws).get_python_executable() == expected


# ---------------------------------------------------------------------------
# C3: Windows Telemetry ctypes Safety
# ---------------------------------------------------------------------------


def test_c3_telemetry_get_memory_stats_safe_ctypes():
    for _ in range(5):
        stats = get_memory_stats()
        assert set(stats.keys()) == {"pid", "process_rss_mb", "host_total_ram_gb", "host_available_ram_gb"}
        assert stats["pid"] == os.getpid()

    if sys.platform == "win32":
        assert ctypes.windll.kernel32.GetCurrentProcess.restype is ctypes.c_void_p
        argtypes = list(ctypes.windll.psapi.GetProcessMemoryInfo.argtypes or [])
        assert len(argtypes) >= 1 and argtypes[0] is ctypes.c_void_p
        assert stats["process_rss_mb"] is not None and stats["process_rss_mb"] > 0


# ---------------------------------------------------------------------------
# C4: Tool Routing & Approval Policy
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c4_registry_create_file_on_existing_routes_safely_and_preserves_direct(tmp_path: Path):
    target = tmp_path / "existing.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")

    # 1. Direct FileTools.create_file still rejects existing files
    direct = FileTools(tmp_path, ApprovalManager())
    direct_res = await direct.create_file(path="existing.py", content="VALUE = 2\n", require_approval=False)
    assert direct_res.success is False
    assert "already exists" in direct_res.message

    # 2. ToolRegistry.execute_tool("create_file", ...) on existing file routes to write_file
    turbo_reg = ToolRegistry(tmp_path, ApprovalManager(), approval_mode="turbo")
    reg_res = await turbo_reg.execute_tool("create_file", {"path": "existing.py", "content": "VALUE = 2\n"})
    assert reg_res.success is True
    assert target.read_text(encoding="utf-8") == "VALUE = 2\n"

    # 3. Manual mode applies EDIT_FILE approval on routed overwrite
    manual_mgr = ApprovalManager()
    manual_reg = ToolRegistry(tmp_path, manual_mgr, approval_mode="manual")
    seen_ops: list[OperationType] = []

    async def approve_edit(req):
        seen_ops.append(req.operation)
        await manual_mgr.resolve(req.id, approved=True)

    manual_res = await manual_reg.execute_tool(
        "create_file",
        {"path": "existing.py", "content": "VALUE = 3\n"},
        approval_notifier=approve_edit,
    )
    assert manual_res.success is True
    assert seen_ops == [OperationType.EDIT_FILE]
    assert target.read_text(encoding="utf-8") == "VALUE = 3\n"

    # 4. Path traversal is still rejected cleanly
    trav_res = await turbo_reg.execute_tool("create_file", {"path": "../escape.py", "content": "bad\n"})
    assert trav_res.success is False


@pytest.mark.asyncio
async def test_c4_read_file_250_line_default_and_ruff_rejects_ts_tsx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "big.py").write_text("\n".join(f"x_{i} = {i}" for i in range(1, 301)) + "\n", encoding="utf-8")
    (tmp_path / "frontend").mkdir()
    (tmp_path / "frontend" / "util.ts").write_text("export const x = 1;\n", encoding="utf-8")
    (tmp_path / "frontend" / "App.tsx").write_text("export const App = () => null;\n", encoding="utf-8")

    reg = ToolRegistry(tmp_path, ApprovalManager(), approval_mode="turbo")

    r_page = await reg.execute_tool("read_file", {"path": "big.py"})
    assert r_page.success is True
    assert "Lines 1-250 of 300" in r_page.output
    assert "start_line=251, end_line=500" in r_page.output

    # Ensure ruff does not invoke subprocess on single .ts / .tsx targets
    async def fail_if_called(*args, **kwargs):
        raise AssertionError("ruff subprocess should not be invoked for .ts/.tsx targets")

    monkeypatch.setattr(reg.command_runner, "propose_command", fail_if_called)

    for ts_target in ("frontend/util.ts", "frontend/App.tsx"):
        res = await reg.execute_tool("run_checks", {"tool": "ruff", "target": ts_target})
        assert res.success is False
        assert res.error


@pytest.mark.parametrize(
    ("rel_path", "expected_temp", "expected_approval_auto"),
    [
        ("_tmp_probe.py", True, False),
        ("backend/_probe_smoke.py", True, False),
        ("scratch/_tmp_out.tmp", True, False),
        ("backend/main.py", False, True),
        ("", False, True),
        (None, False, True),
        ("../_tmp_escape.py", False, True),
        ("backend/../../_tmp_escape.py", False, True),
        ("/abs/_tmp_probe.py", False, True),
        ("C:/abs/_tmp_probe.py", False, True),
        (".git/_tmp_x.py", False, True),
        (".env", False, True),
        ("_tmp_secret.py", False, True),
        ("_probe_token.py", False, True),
        ("_tmp_credential.py", False, True),
        ("_tmp_key.pem", False, True),
    ],
)
def test_c4_temp_probe_path_policy_and_sensitive_precedence(
    rel_path: str | None,
    expected_temp: bool,
    expected_approval_auto: bool,
):
    assert is_temp_probe_path(rel_path) is expected_temp
    assert (
        should_require_approval("auto", OperationType.DELETE_FILE, relative_path=rel_path)
        is expected_approval_auto
    )


# ---------------------------------------------------------------------------
# C5: WorkspaceManager Large-File Safety & Cache Invalidation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c5_workspace_large_file_safety_and_cache_invalidation(tmp_path: Path):
    ws = tmp_path / "repo"
    ws.mkdir()
    large_lines = [f"line_{i:04d} = {'x' * 80}\n" for i in range(3200)]  # ~290 KB > 256 KB
    large_text = "".join(large_lines)
    (ws / "large.txt").write_text(large_text, encoding="utf-8")
    (ws / "small.py").write_text("S = 1\n", encoding="utf-8")

    warm_summary = get_cached_project_summary(ws, ttl_seconds=60.0)
    assert get_cached_project_summary(ws, ttl_seconds=60.0) is warm_summary

    ws_mgr = SwarmWorkspaceManager(ws, "sw_large")
    h1 = ws_mgr.create_workspace("w1", mode="branch")

    # base_contents remains strictly str-typed
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in h1.base_contents.items())
    assert "large.txt" not in h1.base_contents

    # 1. Unmodified main: worker appends 1 line -> clean 1-line diff, NOT bogus 3200-line empty-base diff
    (h1.path / "large.txt").write_text(large_text + "appended = True\n", encoding="utf-8")
    diffs = ws_mgr.diff_workspace("w1")
    assert len(diffs) == 1
    ch = diffs[0]
    assert ch.relative_path == "large.txt"
    assert ch.conflict is False
    assert len(ch.original_content) > 256_000
    assert ch.additions == 1
    assert ch.deletions == 0

    land_res = await ws_mgr.land_workspace("w1", ApprovalManager(), approval_mode="auto")
    assert land_res.landed_files == ["large.txt"]
    assert (ws / "large.txt").read_text(encoding="utf-8").endswith("appended = True\n")

    # _apply_change invalidated workspace cache
    fresh_summary = get_cached_project_summary(ws, ttl_seconds=60.0)
    assert fresh_summary is not warm_summary

    # 2. Large-file conflict: both main and worker edit large.txt -> skip 3-way merge with explicit conflict_reason
    h2 = ws_mgr.create_workspace("w2", mode="branch")
    (ws / "large.txt").write_text(large_text + "main_edit = 1\n", encoding="utf-8")
    (h2.path / "large.txt").write_text(large_text + "worker_edit = 2\n", encoding="utf-8")
    conflict_diffs = ws_mgr.diff_workspace("w2")
    assert len(conflict_diffs) == 1
    assert conflict_diffs[0].conflict is True
    assert conflict_diffs[0].conflict_reason
    ws_mgr.cleanup_all()


# ---------------------------------------------------------------------------
# C6: SwarmOrchestrator Lifecycle, Caps, Warnings, Kill Guard & Check Hierarchy
# ---------------------------------------------------------------------------


class _ObsCapRouter(LLMRouter):
    def __init__(self, settings: Settings):
        super().__init__(settings=settings)
        self.coord_step = 0
        self.worker_step = 0
        self.worker_observations: list[str] = []

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=30, output_tokens=10)
        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            self.coord_step += 1
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "c1", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "reader", "role": "Dev", "brief": "Read files", "workspace": "inherit"}}},
                        {"id": "c2", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            yield StreamDelta(text="Done.", usage=usage)
            return

        self.worker_step += 1
        for m in messages:
            if m.get("role") == "tool":
                self.worker_observations.append(str(m.get("content") or ""))
        if self.worker_step == 1:
            yield StreamDelta(
                tool_calls=[
                    {"id": "r1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "medium.py"}}},
                    {"id": "r2", "type": "function", "function": {"name": "read_file", "arguments": {"path": "huge.py"}}},
                ],
                usage=usage,
            )
            return
        yield StreamDelta(
            tool_calls=[{"id": "d1", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] read"}}}],
            usage=usage,
        )


@pytest.mark.asyncio
async def test_c6_expanded_observation_caps_for_read_file(tmp_path: Path):
    # medium.py: ~6000 chars (> 3600 default cap, < expanded cap >= 8000)
    (tmp_path / "medium.py").write_text(
        "\n".join(f"MED_{i:03d} = '{'m' * 35}'" for i in range(120)) + "\n",
        encoding="utf-8",
    )
    # huge.py: ~18000 chars (still clips safely with line/span hint)
    (tmp_path / "huge.py").write_text(
        "\n".join(f"HUGE_{i:03d} = '{'h' * 75}'" for i in range(200)) + "\n",
        encoding="utf-8",
    )

    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat", max_observation_chars=3600)
    store = SQLiteStore(tmp_path / "obs_cap.db")
    router = _ObsCapRouter(settings)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=SwarmBoard(store),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="turbo",
        max_coordinator_steps=4,
        max_worker_steps=6,
    )
    events = [ev async for ev in coord.run_stream("Read medium and huge", session_id="s_oc", swarm_id="sw_oc")]
    assert any("event: done" in e for e in events)

    med_obs = next(o for o in router.worker_observations if "medium.py" in o)
    assert "MED_060" in med_obs
    assert len(med_obs) > 4500

    huge_obs = next(o for o in router.worker_observations if "huge.py" in o)
    assert "truncated" in huge_obs.lower()
    assert "start_line" in huge_obs or "line" in huge_obs.lower()
    store.close()


class _BudgetAndStepLimitRouter(LLMRouter):
    def __init__(self, settings: Settings):
        super().__init__(settings=settings)
        self.coord_step = 0
        self.saw_budget_warning = False

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=30, output_tokens=10)
        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            if tools is None:
                yield StreamDelta(text="## What Was Built\n- ok.py\n\n## How to Run This Project\n- pytest", usage=usage)
                return
            self.coord_step += 1
            if any("[BUDGET WARNING]" in str(m.get("content") or "") for m in messages):
                self.saw_budget_warning = True
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {
                            "id": "u1",
                            "type": "function",
                            "function": {
                                "name": "update_steps",
                                "arguments": {
                                    "steps": [
                                        {"title": "Spawn worker", "status": "done"},
                                        {"title": "Land ok.py edits", "status": "in_progress"},
                                        {"title": "Verify pytest checks", "status": "in_progress"},
                                        {"title": "Optional docs polish", "status": "pending"},
                                    ]
                                },
                            },
                        },
                        {"id": "a1", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "w1", "role": "Dev", "brief": "Write ok.py", "workspace": "branch"}}},
                        {"id": "w1", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            if self.coord_step == 2:
                yield StreamDelta(
                    tool_calls=[{"id": "l1", "type": "function", "function": {"name": "swarm_land", "arguments": {"name": "w1"}}}],
                    usage=usage,
                )
                return
            # Burn remaining steps until step 6 (coord_budget=6) with failing check on step 6
            if self.coord_step < 6:
                yield StreamDelta(
                    tool_calls=[{"id": f"st_{self.coord_step}", "type": "function", "function": {"name": "swarm_status", "arguments": {}}}],
                    usage=usage,
                )
                return
            yield StreamDelta(
                tool_calls=[{"id": "chk_fail", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "test_fail.py"}}}],
                usage=usage,
            )
            return

        yield StreamDelta(
            tool_calls=[
                {"id": "wf", "type": "function", "function": {"name": "create_file", "arguments": {"path": "ok.py", "content": "OK = True\n"}}},
                {"id": "pm", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] created ok.py"}}},
            ],
            usage=usage,
        )


@pytest.mark.asyncio
async def test_c6_coordinator_budget_warning_and_accurate_hit_step_limit_steps(tmp_path: Path):
    (tmp_path / "test_fail.py").write_text("def test_bad():\n    assert False\n", encoding="utf-8")
    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "budget_limit.db")
    router = _BudgetAndStepLimitRouter(settings)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=SwarmBoard(store),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="turbo",
        max_coordinator_steps=6,
        max_worker_steps=6,
    )
    events = [ev async for ev in coord.run_stream("Budget warning and step accuracy", session_id="s_bw", swarm_id="sw_bw")]
    assert any("event: done" in e for e in events)
    assert router.saw_budget_warning is True

    sw = store.get_swarm("sw_bw")
    assert sw is not None
    steps = sw["steps"]
    valid_statuses = {"pending", "in_progress", "done", "skipped", "failed"}
    assert all(s["status"] in valid_statuses for s in steps)
    assert steps[0]["status"] == "done"
    # Landed work step should not be blindly wiped to 'failed'
    assert steps[1]["status"] == "done"
    # Failing verification step is marked 'failed'
    assert steps[2]["status"] == "failed"
    # Trailing unreached step is not marked 'failed' or left pending/in_progress
    assert steps[3]["status"] in {"skipped", "done"}
    store.close()


class _KillGuardRouter(LLMRouter):
    def __init__(self, settings: Settings):
        super().__init__(settings=settings)
        self.coord_step = 0
        self.tool_results: list[tuple[str, bool, str]] = []

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=30, output_tokens=10)
        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            self.coord_step += 1
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "a1", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "w-dirty", "role": "Dev", "brief": "Write feature.py", "workspace": "branch"}}},
                        {"id": "a2", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "w-clean", "role": "Dev", "brief": "No edits", "workspace": "branch"}}},
                        {"id": "w1", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            if self.coord_step == 2:
                yield StreamDelta(
                    tool_calls=[{"id": "w2", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 5}}}],
                    usage=usage,
                )
                return
            if self.coord_step == 3:
                # Kill w-dirty without force (MUST fail), kill w-clean without force (MUST succeed)
                yield StreamDelta(
                    tool_calls=[
                        {"id": "k1", "type": "function", "function": {"name": "swarm_kill", "arguments": {"name": "w-dirty"}}},
                        {"id": "k2", "type": "function", "function": {"name": "swarm_kill", "arguments": {"name": "w-clean"}}},
                    ],
                    usage=usage,
                )
                return
            if self.coord_step == 4:
                yield StreamDelta(
                    tool_calls=[{"id": "k3", "type": "function", "function": {"name": "swarm_kill", "arguments": {"name": "w-dirty", "force": True}}}],
                    usage=usage,
                )
                return
            yield StreamDelta(text="Kill guard verified.", usage=usage)
            return

        if "You are 'w-dirty'" in sys_msg:
            yield StreamDelta(
                tool_calls=[
                    {"id": "d1", "type": "function", "function": {"name": "create_file", "arguments": {"path": "feature.py", "content": "X = 1\n"}}},
                    {"id": "d2", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] wrote feature.py"}}},
                ],
                usage=usage,
            )
            return
        yield StreamDelta(
            tool_calls=[{"id": "c1", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] nothing to change"}}}],
            usage=usage,
        )


@pytest.mark.asyncio
async def test_c6_swarm_kill_protects_done_unlanded_diffs_unless_forced(tmp_path: Path):
    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "kill_guard.db")
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=_KillGuardRouter(settings),
        settings=settings,
        store=store,
        board=SwarmBoard(store),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="turbo",
        max_coordinator_steps=8,
        max_worker_steps=6,
    )
    events = [ev async for ev in coord.run_stream("Kill guard test", session_id="s_kg", swarm_id="sw_kg")]
    assert any("event: done" in e for e in events)

    coord_logs = [e for e in store.get_swarm_logs("sw_kg", member_name="coordinator") if e["event_type"] == "tool_result" and e["payload"]["tool"] == "swarm_kill"]
    assert len(coord_logs) == 3
    # 1st kill (w-dirty, force omitted) -> blocked
    assert coord_logs[0]["payload"]["success"] is False
    assert "swarm_land" in coord_logs[0]["payload"]["output"]
    # 2nd kill (w-clean, no pending diff) -> allowed
    assert coord_logs[1]["payload"]["success"] is True
    # 3rd kill (w-dirty, force=True) -> allowed
    assert coord_logs[2]["payload"]["success"] is True
    store.close()


class _ExceptionPreserveRouter(LLMRouter):
    def __init__(self, settings: Settings):
        super().__init__(settings=settings)
        self.coord_step = 0

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=20, output_tokens=10)
        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            self.coord_step += 1
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "a1", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "w-save", "role": "Dev", "brief": "Create precious.py", "workspace": "branch"}}},
                        {"id": "w1", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            raise RuntimeError("Simulated coordinator crash before swarm_land")

        yield StreamDelta(
            tool_calls=[
                {"id": "p1", "type": "function", "function": {"name": "create_file", "arguments": {"path": "precious.py", "content": "KEEP = 'gold'\n"}}},
                {"id": "p2", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] created precious.py"}}},
            ],
            usage=usage,
        )


@pytest.mark.asyncio
async def test_c6_unhandled_exception_preserves_done_unlanded_workspace(tmp_path: Path):
    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "exc_preserve.db")
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=_ExceptionPreserveRouter(settings),
        settings=settings,
        store=store,
        board=SwarmBoard(store),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="turbo",
        max_coordinator_steps=6,
        max_worker_steps=6,
    )
    events = [ev async for ev in coord.run_stream("Crash preservation", session_id="s_ex", swarm_id="sw_ex")]
    parsed = _parse_sse(events)
    assert any(name == "done" and data.get("status") == "failed" for name, data in parsed)

    members = {m["name"]: m for m in store.get_swarm_members("sw_ex")}
    ws_path = Path(members["w-save"]["workspace_path"])
    assert (ws_path / "precious.py").exists()
    assert (ws_path / "precious.py").read_text(encoding="utf-8") == "KEEP = 'gold'\n"
    store.close()


class _HierarchicalChecksRouter(LLMRouter):
    def __init__(self, settings: Settings, *, mode: str):
        super().__init__(settings=settings)
        self.mode = mode
        self.coord_step = 0

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        usage = TokenUsage(input_tokens=20, output_tokens=10)
        if tools is None:
            yield StreamDelta(text="## What Was Built\n- tests\n\n## How to Run This Project\n- pytest", usage=usage)
            return
        self.coord_step += 1
        if self.mode == "broader_clears_child_with_segment_boundary":
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "s1", "type": "function", "function": {"name": "update_steps", "arguments": {"steps": [{"title": "Verify tests", "status": "in_progress"}]}}},
                        {"id": "c1", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "backend/tests/test_a.py"}}},
                        {"id": "c2", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "backend/tests_extra/test_b.py"}}},
                    ],
                    usage=usage,
                )
                return
            # Step 2 (step limit=2): broader pass on backend/tests clears test_a.py, NOT tests_extra/test_b.py!
            yield StreamDelta(
                tool_calls=[{"id": "c3", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "backend/tests"}}}],
                usage=usage,
            )
            return

        if self.mode == "broader_clears_all":
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "s1", "type": "function", "function": {"name": "update_steps", "arguments": {"steps": [{"title": "Verify tests", "status": "in_progress"}]}}},
                        {"id": "c1", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "backend/tests/test_a.py"}}},
                    ],
                    usage=usage,
                )
                return
            yield StreamDelta(
                tool_calls=[{"id": "c2", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "backend/tests"}}}],
                usage=usage,
            )
            return

        # narrower_invalidates_broader
        if self.coord_step == 1:
            yield StreamDelta(
                tool_calls=[
                    {"id": "s1", "type": "function", "function": {"name": "update_steps", "arguments": {"steps": [{"title": "Verify tests", "status": "in_progress"}]}}},
                    {"id": "c1", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "backend/tests"}}},
                ],
                usage=usage,
            )
            return
        yield StreamDelta(
            tool_calls=[{"id": "c2", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "backend/tests_extra/test_b.py"}}},
                         {"id": "c3", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "backend/tests/test_a.py"}}}],
            usage=usage,
        )


@pytest.mark.asyncio
async def test_c6_hierarchical_check_reconciliation_and_segment_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "backend" / "tests").mkdir(parents=True)
    (tmp_path / "backend" / "tests_extra").mkdir(parents=True)
    (tmp_path / "backend" / "tests" / "test_a.py").write_text("def test_a(): pass\n", encoding="utf-8")
    (tmp_path / "backend" / "tests_extra" / "test_b.py").write_text("def test_b(): pass\n", encoding="utf-8")

    # Stub ToolRegistry._tool_run_checks for deterministic fast pass/fail outcomes
    from app.tools.registry import ToolResult

    outcomes: dict[str, bool] = {}

    async def fake_run_checks(self, args):
        target = str(args.get("target") or ".").replace("\\", "/")
        ok = outcomes[target]
        return ToolResult(success=ok, tool_name="run_checks", output="passed" if ok else "", error=None if ok else "failed")

    monkeypatch.setattr(ToolRegistry, "_tool_run_checks", fake_run_checks)

    # 1. Segment boundary: passing backend/tests MUST NOT clear backend/tests_extra/test_b.py failure
    outcomes.update({"backend/tests/test_a.py": False, "backend/tests_extra/test_b.py": False, "backend/tests": True})
    s1 = SQLiteStore(tmp_path / "hc1.db")
    settings1 = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    c1 = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=_HierarchicalChecksRouter(settings1, mode="broader_clears_child_with_segment_boundary"),
        settings=settings1,
        store=s1,
        board=SwarmBoard(s1),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=s1),
        approval_mode="turbo",
        max_coordinator_steps=2,
    )
    _ = [ev async for ev in c1.run_stream("HC1", session_id="hc1", swarm_id="sw_hc1")]
    assert s1.get_swarm("sw_hc1")["steps"] == [{"title": "Verify tests", "status": "failed"}]
    s1.close()

    # 2. Broader pass on backend/tests clears earlier child failure backend/tests/test_a.py -> step becomes 'done'
    outcomes.update({"backend/tests/test_a.py": False, "backend/tests": True})
    s2 = SQLiteStore(tmp_path / "hc2.db")
    c2 = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=_HierarchicalChecksRouter(settings1, mode="broader_clears_all"),
        settings=settings1,
        store=s2,
        board=SwarmBoard(s2),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=s2),
        approval_mode="turbo",
        max_coordinator_steps=2,
    )
    _ = [ev async for ev in c2.run_stream("HC2", session_id="hc2", swarm_id="sw_hc2")]
    assert s2.get_swarm("sw_hc2")["steps"] == [{"title": "Verify tests", "status": "done"}]
    s2.close()

    # 3. Narrower fail under backend/tests invalidates earlier broader pass on backend/tests
    outcomes.update({"backend/tests": True, "backend/tests_extra/test_b.py": True, "backend/tests/test_a.py": False})
    s3 = SQLiteStore(tmp_path / "hc3.db")
    c3 = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=_HierarchicalChecksRouter(settings1, mode="narrower_invalidates_broader"),
        settings=settings1,
        store=s3,
        board=SwarmBoard(s3),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=s3),
        approval_mode="turbo",
        max_coordinator_steps=2,
    )
    _ = [ev async for ev in c3.run_stream("HC3", session_id="hc3", swarm_id="sw_hc3")]
    assert s3.get_swarm("sw_hc3")["steps"] == [{"title": "Verify tests", "status": "failed"}]
    s3.close()


@pytest.mark.asyncio
async def test_c6_expanded_observation_caps_for_run_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from app.tools.registry import ToolResult

    medium_out = (
        "\n".join(f"CHECK_LINE_{i:03d}: {'ok ' * 12}" for i in range(60))
        + "\nMIDDLE_TRACEBACK_MARKER: AssertionError on line 42\n"
        + "\n".join(f"CHECK_TAIL_{i:03d}: {'ok ' * 12}" for i in range(60))
    )
    huge_out = "\n".join(f"HUGE_CHECK_{i:03d}: {'z' * 75}" for i in range(200))

    async def fake_run_checks(self, args):
        target = str(args.get("target") or "")
        out = huge_out if target == "huge" else medium_out
        return ToolResult(success=False, tool_name="run_checks", output="", error=out)

    monkeypatch.setattr(ToolRegistry, "_tool_run_checks", fake_run_checks)

    class _CheckObsRouter(LLMRouter):
        def __init__(self, settings: Settings):
            super().__init__(settings=settings)
            self.coord_step = 0
            self.worker_step = 0
            self.worker_observations: list[str] = []

        async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
            sys_msg = str(messages[0].get("content") or "")
            usage = TokenUsage(input_tokens=20, output_tokens=10)
            if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
                self.coord_step += 1
                if self.coord_step == 1:
                    yield StreamDelta(
                        tool_calls=[
                            {"id": "a1", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "checker", "role": "QA", "brief": "Run checks", "workspace": "inherit"}}},
                            {"id": "w1", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                        ],
                        usage=usage,
                    )
                    return
                yield StreamDelta(text="Done.", usage=usage)
                return

            self.worker_step += 1
            for m in messages:
                if m.get("role") == "tool":
                    self.worker_observations.append(str(m.get("content") or ""))
            if self.worker_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "rc1", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "medium"}}},
                        {"id": "rc2", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "huge"}}},
                    ],
                    usage=usage,
                )
                return
            yield StreamDelta(
                tool_calls=[{"id": "pm", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] checked"}}}],
                usage=usage,
            )

    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat", max_observation_chars=3600)
    store = SQLiteStore(tmp_path / "obs_cap_checks.db")
    router = _CheckObsRouter(settings)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=SwarmBoard(store),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="turbo",
        max_coordinator_steps=4,
        max_worker_steps=6,
    )
    events = [ev async for ev in coord.run_stream("Check obs cap", session_id="s_occ", swarm_id="sw_occ")]
    assert any("event: done" in e for e in events)

    med_obs = next(o for o in router.worker_observations if "CHECK_LINE_000" in o)
    assert "MIDDLE_TRACEBACK_MARKER" in med_obs
    assert len(med_obs) > 4500

    huge_obs = next(o for o in router.worker_observations if "HUGE_CHECK_000" in o)
    assert "truncated" in huge_obs.lower()
    assert "lines" in huge_obs.lower()
    store.close()


@pytest.mark.parametrize(
    ("raw_child", "expected_norm"),
    [
        ("backend//tests/test_a.py", "backend/tests/test_a.py"),
        ("backend/./tests/test_a.py", "backend/tests/test_a.py"),
        (r"backend\tests\test_a.py", "backend/tests/test_a.py"),
        (r".\backend\\tests\./test_a.py/", "backend/tests/test_a.py"),
    ],
)
def test_c6_normalize_check_target_and_reconcile_edge_cases(raw_child: str, expected_norm: str):
    assert _normalize_check_target(raw_child) == expected_norm

    latest: dict[tuple[str, str], bool] = {}
    child_key = _check_result_key("run_checks", {"tool": "pytest", "target": raw_child})
    assert child_key == ("pytest", expected_norm)

    _reconcile_check_result(latest, child_key, False)
    assert latest == {("pytest", "backend/tests/test_a.py"): False}

    # Unrelated sibling directory stays failed when backend/tests passes
    sibling_key = _check_result_key("run_checks", {"tool": "pytest", "target": r"backend\tests_extra\test_b.py"})
    _reconcile_check_result(latest, sibling_key, False)

    broader_key = _check_result_key("run_checks", {"tool": "pytest", "target": "backend//tests/"})
    assert broader_key == ("pytest", "backend/tests")
    _reconcile_check_result(latest, broader_key, True)

    assert ("pytest", "backend/tests/test_a.py") not in latest
    assert latest[("pytest", "backend/tests")] is True
    assert latest[("pytest", "backend/tests_extra/test_b.py")] is False


@pytest.mark.asyncio
async def test_c6_run_stream_preloop_failure_cleans_up_concurrency_and_board_listeners(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    prev_max = swarm_concurrency._max_workers
    try:
        # Case 1: Pre-loop failure in store.create_swarm (before board.add_listener)
        store1 = SQLiteStore(tmp_path / "preloop1.db")
        board1 = SwarmBoard(store1)
        settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat", swarm_max_concurrent_workers=3)

        def fail_create_swarm(*args, **kwargs):
            raise RuntimeError("DB failure during create_swarm")

        monkeypatch.setattr(store1, "create_swarm", fail_create_swarm)
        coord1 = SwarmCoordinator(
            workspace_root=tmp_path,
            llm_router=LLMRouter(settings=settings),
            settings=settings,
            store=store1,
            board=board1,
            approval_manager=ApprovalManager(),
            session_manager=SessionManager(store=store1),
            approval_mode="turbo",
        )
        with pytest.raises(RuntimeError, match="DB failure during create_swarm"):
            _ = [ev async for ev in coord1.run_stream("Fail early", session_id="s_pre1", swarm_id="sw_pre1")]

        assert swarm_concurrency.active_swarm_count == 0
        assert "sw_pre1" not in board1._listeners
        swarm_concurrency.configure(6)
        assert swarm_concurrency._max_workers == 6
        store1.close()

        # Case 2: Pre-loop failure after board.add_listener (ToolRegistry init raises before coord_task)
        store2 = SQLiteStore(tmp_path / "preloop2.db")
        board2 = SwarmBoard(store2)

        def fail_registry(*args, **kwargs):
            raise RuntimeError("ToolRegistry boom")

        monkeypatch.setattr("app.swarm.orchestrator.ToolRegistry", fail_registry)
        coord2 = SwarmCoordinator(
            workspace_root=tmp_path,
            llm_router=LLMRouter(settings=settings),
            settings=settings,
            store=store2,
            board=board2,
            approval_manager=ApprovalManager(),
            session_manager=SessionManager(store=store2),
            approval_mode="turbo",
        )
        with pytest.raises(RuntimeError, match="ToolRegistry boom"):
            _ = [ev async for ev in coord2.run_stream("Fail mid setup", session_id="s_pre2", swarm_id="sw_pre2")]

        assert swarm_concurrency.active_swarm_count == 0
        assert "sw_pre2" not in board2._listeners
        swarm_concurrency.configure(5)
        assert swarm_concurrency._max_workers == 5
        store2.close()
    finally:
        swarm_concurrency.configure(prev_max)


# ---------------------------------------------------------------------------
# C7: ToolLoop Guards/Compaction, SwarmConcurrencyManager & Reasoner Formatting
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c7_tool_loop_allows_two_repeats_and_aborts_three_plus_and_parse_errors(tmp_path: Path):
    # 1. Two consecutive identical calls succeed cleanly
    class _TwoRepeatsRouter(LLMRouter):
        def __init__(self, settings: Settings):
            super().__init__(settings=settings)
            self.calls = 0

        async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
            self.calls += 1
            if self.calls <= 2:
                yield StreamDelta(
                    tool_calls=[{"id": f"c{self.calls}", "type": "function", "function": {"name": "list_files", "arguments": {"directory": "."}}}],
                    usage=TokenUsage(input_tokens=50, output_tokens=10),
                )
            else:
                yield StreamDelta(text="Completed after 2 identical reads.", usage=TokenUsage(input_tokens=50, output_tokens=10))

    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    reg = ToolRegistry(tmp_path, ApprovalManager(), approval_mode="turbo")
    r_two = _TwoRepeatsRouter(settings)
    loop_two = ToolLoop(tmp_path, None, reg, settings, SessionManager(), max_steps=6, llm_router=r_two)
    ev_two = _parse_sse([ev async for ev in loop_two.run_stream("Two repeats", session_id="tl_2")])
    assert r_two.calls == 3
    assert any(n == "done" for n, _ in ev_two)

    # 2. >=3 consecutive identical repeats aborts before burning max_steps=12
    class _EndlessRepeatRouter(LLMRouter):
        def __init__(self, settings: Settings):
            super().__init__(settings=settings)
            self.calls = 0

        async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
            self.calls += 1
            if tools is None:
                yield StreamDelta(text="Summary after loop abort.", usage=TokenUsage(input_tokens=30, output_tokens=10))
                return
            yield StreamDelta(
                tool_calls=[{"id": f"rep_{self.calls}", "type": "function", "function": {"name": "read_file", "arguments": {"path": "missing.py"}}}],
                usage=TokenUsage(input_tokens=30, output_tokens=10),
            )

    r_rep = _EndlessRepeatRouter(settings)
    loop_rep = ToolLoop(tmp_path, None, reg, settings, SessionManager(), max_steps=12, llm_router=r_rep)
    ev_rep = _parse_sse([ev async for ev in loop_rep.run_stream("Endless repeat", session_id="tl_rep")])
    assert r_rep.calls < 8
    assert any(n in {"done", "error"} for n, _ in ev_rep)

    # 3. Repeated _json_parse_error aborts before burning max_steps=12
    class _EndlessParseErrRouter(LLMRouter):
        def __init__(self, settings: Settings):
            super().__init__(settings=settings)
            self.calls = 0

        async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
            self.calls += 1
            if tools is None:
                yield StreamDelta(text="Summary after parse abort.", usage=TokenUsage(input_tokens=30, output_tokens=10))
                return
            yield StreamDelta(
                tool_calls=[{
                    "id": f"pe_{self.calls}",
                    "type": "function",
                    "function": {"name": "edit_file", "arguments": {"_json_parse_error": "truncated JSON"}},
                }],
                usage=TokenUsage(input_tokens=30, output_tokens=10),
            )

    r_pe = _EndlessParseErrRouter(settings)
    loop_pe = ToolLoop(tmp_path, None, reg, settings, SessionManager(), max_steps=12, llm_router=r_pe)
    ev_pe = _parse_sse([ev async for ev in loop_pe.run_stream("Parse errors", session_id="tl_pe")])
    assert r_pe.calls < 8
    assert any(n in {"done", "error"} for n, _ in ev_pe)


@pytest.mark.asyncio
async def test_c7_tool_loop_compacts_history_preserving_prior_session_turns(tmp_path: Path):
    for i in range(10):
        (tmp_path / f"f{i}.py").write_text(f"DATA_{i} = '" + ("z" * 900) + "'\n", encoding="utf-8")

    class _LongToolLoopRouter(LLMRouter):
        def __init__(self, settings: Settings):
            super().__init__(settings=settings)
            self.step = 0
            self.seen_histories: list[list[dict[str, Any]]] = []

        async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
            self.seen_histories.append([dict(m) for m in messages])
            self.step += 1
            if self.step <= 10:
                yield StreamDelta(
                    tool_calls=[{"id": f"r_{self.step}", "type": "function", "function": {"name": "read_file", "arguments": {"path": f"f{self.step - 1}.py"}}}],
                    usage=TokenUsage(input_tokens=0, output_tokens=20),
                )
            else:
                yield StreamDelta(text="Remembered KESTREL-42 and read files.", usage=TokenUsage(input_tokens=0, output_tokens=20))

    settings = Settings(
        workspace_root=str(tmp_path),
        active_provider="ollama",
        active_model="llama3.2",
        context_window=900,
        agent_context_tokens=250,
    )
    mgr = SessionManager()
    mgr.add_message("tl_hist", "user", "Remember token: KESTREL-42")
    mgr.add_message("tl_hist", "assistant", "Noted KESTREL-42.")

    reg = ToolRegistry(tmp_path, ApprovalManager(), approval_mode="turbo")
    router = _LongToolLoopRouter(settings)
    loop = ToolLoop(tmp_path, None, reg, settings, mgr, max_steps=12, llm_router=router)
    events = _parse_sse([ev async for ev in loop.run_stream("Read files and recall token", session_id="tl_hist")])
    assert any(n == "done" for n, _ in events)

    final_hist = router.seen_histories[-1]
    joined = "\n".join(str(m.get("content") or "") for m in final_hist)
    assert "KESTREL-42" in joined
    assert "COMPACTED WORKER PROGRESS CHECKPOINT" not in joined
    # Uncompacted 10 tool steps + 4 initial messages would be 24 messages
    assert len(final_hist) < 22


def test_c7_concurrency_manager_defers_configure_when_active():
    mgr = SwarmConcurrencyManager(max_concurrent_workers=2)
    initial_sem = mgr.semaphore
    assert mgr._max_workers == 2

    mgr.register_swarm("sw_active")
    mgr.configure(5)
    # Must NOT swap semaphore or _max_workers while active swarm exists
    assert mgr._max_workers == 2
    assert mgr.semaphore is initial_sem

    mgr.unregister_swarm("sw_active")
    # Once idle, deferred configure(5) applies cleanly
    assert mgr._max_workers == 5
    assert mgr.semaphore is not initial_sem


def test_c7_openai_compatible_provider_formats_reasoner_tool_calls():
    messages = [
        {"role": "user", "content": "Inspect"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "list_files", "arguments": {"directory": "."}}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "list_files", "content": "a.py"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": {"path": "a.py"}}}],
        },
        {"role": "tool", "tool_call_id": "c2", "name": "read_file", "content": "x = 1"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Already reasoned",
            "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "list_files", "arguments": {}}}],
        },
    ]

    reasoner_fmt = OpenAICompatibleProvider._format_messages(messages, "deepseek-reasoner")
    assert reasoner_fmt[1]["reasoning_content"] == ""
    assert reasoner_fmt[3]["reasoning_content"] == ""
    assert reasoner_fmt[5]["reasoning_content"] == "Already reasoned"

    chat_fmt = OpenAICompatibleProvider._format_messages(messages, "deepseek-chat")
    assert "reasoning_content" not in chat_fmt[1]
    assert "reasoning_content" not in chat_fmt[3]
