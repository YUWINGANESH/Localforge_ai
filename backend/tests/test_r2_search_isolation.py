"""Regression tests for R2: hard-ignore isolation in search, scanner, and list_files."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.context.scanner import (
    DEFAULT_IGNORE_DIRS,
    WorkspaceScanner,
    is_ignored_rel_path,
    is_link_or_junction,
)
from app.context.search import CodeSearchEngine
from app.security.approval_manager import ApprovalManager
from app.tools.registry import ToolRegistry


def test_default_ignore_dirs_contains_all_required_entries():
    required = {
        ".localforge",
        ".git",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        "dist",
        "build",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".next",
        ".nuxt",
        "coverage",
        "out",
        ".idea",
        ".vscode",
    }
    assert required <= DEFAULT_IGNORE_DIRS


def test_is_ignored_rel_path_strictly_relative():
    assert is_ignored_rel_path(".localforge") is True
    assert is_ignored_rel_path(".localforge/swarms/sw1/worker/app.py") is True
    assert is_ignored_rel_path("frontend/node_modules/react/index.js") is True
    assert is_ignored_rel_path(".git/HEAD") is True
    assert is_ignored_rel_path(".github/workflows/ci.yml") is True
    assert is_ignored_rel_path("src/main.py") is False
    assert is_ignored_rel_path(".") is False


def test_search_and_scanner_exclude_localforge_and_ignored_without_gitignore(tmp_path: Path):
    # Deliberately NO .gitignore in workspace
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "deepdive.py").write_text(
        "class DeepDiveEngine:\n"
        "    TOKEN = 'UNIQUE_SEARCH_TOKEN'\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "helper.ts").write_text(
        "export function renderWidget() { return 'UNIQUE_SEARCH_TOKEN'; }\n",
        encoding="utf-8",
    )

    ignored_dirs = [
        ".localforge/swarms/swarm_e82e9f769d/fixlogic/src",
        ".git/objects",
        "node_modules/pkg",
        "__pycache__",
        ".venv/lib",
        "venv/lib",
        "dist",
        "build",
        ".pytest_cache/v",
        ".ruff_cache/0.1",
        ".mypy_cache/3.13",
        ".next/server",
        ".nuxt/dist",
        "coverage",
        "out",
        ".idea",
        ".vscode",
    ]
    for rel_dir in ignored_dirs:
        d = tmp_path / rel_dir
        d.mkdir(parents=True)
        (d / "deepdive.py").write_text(
            "class DeepDiveEngine:\n"
            "    TOKEN = 'UNIQUE_SEARCH_TOKEN'\n",
            encoding="utf-8",
        )

    scanner = WorkspaceScanner(tmp_path)
    summary = scanner.scan()
    assert summary.total_files_scanned == 2
    assert ".localforge" not in summary.structure_tree
    assert "node_modules" not in summary.structure_tree

    engine = CodeSearchEngine(tmp_path)
    text_res = engine.search("UNIQUE_SEARCH_TOKEN", search_type="text", max_results=50)
    assert [r.relative_path for r in text_res.results] == ["src/deepdive.py", "src/helper.ts"]

    sym_res = engine.search("DeepDiveEngine", search_type="symbol", max_results=50)
    assert [r.relative_path for r in sym_res.results] == ["src/deepdive.py"]

    fn_res = engine.search("deepdive.py", search_type="filename", max_results=50)
    assert [r.relative_path for r in fn_res.results] == ["src/deepdive.py"]


def test_isolated_worker_inside_localforge_still_searches_own_files(tmp_path: Path):
    # Worker workspace itself lives inside <repo>/.localforge/swarms/<id>/<worker>
    worker_ws = tmp_path / ".localforge" / "swarms" / "sw_123" / "worker-a"
    (worker_ws / "src").mkdir(parents=True)
    (worker_ws / "src" / "app.py").write_text("def worker_fn():\n    return 'OK'\n", encoding="utf-8")
    # Nested .localforge inside worker_ws must still be ignored
    (worker_ws / ".localforge" / "nested").mkdir(parents=True)
    (worker_ws / ".localforge" / "nested" / "app.py").write_text("def worker_fn():\n    return 'BAD'\n", encoding="utf-8")

    engine = CodeSearchEngine(worker_ws)
    res = engine.search("worker_fn", search_type="symbol")
    assert [r.relative_path for r in res.results] == ["src/app.py"]


@pytest.mark.asyncio
async def test_list_files_rejects_direct_ignored_dirs_and_sorts_results(tmp_path: Path):
    (tmp_path / "b.py").write_text("B = 2\n", encoding="utf-8")
    (tmp_path / "a.py").write_text("A = 1\n", encoding="utf-8")
    (tmp_path / ".localforge" / "swarms" / "sw1" / "w1").mkdir(parents=True)
    (tmp_path / ".localforge" / "swarms" / "sw1" / "w1" / "snap.py").write_text("S = 1\n", encoding="utf-8")
    (tmp_path / "node_modules" / "dep").mkdir(parents=True)
    (tmp_path / "node_modules" / "dep" / "index.js").write_text("x = 1\n", encoding="utf-8")

    registry = ToolRegistry(tmp_path, ApprovalManager(), approval_mode="turbo")

    root_res = await registry.execute_tool("list_files", {"directory": "."})
    assert root_res.success is True
    assert root_res.output.splitlines() == ["a.py", "b.py"]

    for ignored_target in (".localforge", ".localforge/swarms", "node_modules", "__pycache__"):
        if ignored_target == "__pycache__":
            (tmp_path / "__pycache__").mkdir(exist_ok=True)
        res = await registry.execute_tool("list_files", {"directory": ignored_target})
        assert res.success is True
        assert res.output == "(Directory is ignored by workspace policy)"

    (tmp_path / ".git").mkdir(exist_ok=True)
    git_res = await registry.execute_tool("list_files", {"directory": ".git"})
    assert git_res.success is False
    assert "restricted" in (git_res.error or "").lower()


@pytest.mark.asyncio
async def test_junction_reparse_point_skipped_in_search_scanner_and_list_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "real.py").write_text("MARKER = 'REAL'\n", encoding="utf-8")
    fake_junction = tmp_path / "linked_dir"
    fake_junction.mkdir()
    (fake_junction / "hidden.py").write_text("MARKER = 'JUNCTION'\n", encoding="utf-8")

    orig_lstat = os.lstat

    def fake_lstat(path, *args, **kwargs):
        st = orig_lstat(path, *args, **kwargs)
        if Path(path) == fake_junction:
            return SimpleNamespace(st_file_attributes=0x400, st_mode=st.st_mode)
        return st

    monkeypatch.setattr(os, "lstat", fake_lstat)
    assert is_link_or_junction(fake_junction) is True

    summary = WorkspaceScanner(tmp_path).scan()
    assert summary.total_files_scanned == 1
    assert "hidden.py" not in summary.structure_tree

    search_res = CodeSearchEngine(tmp_path).search("MARKER", search_type="text")
    assert [r.relative_path for r in search_res.results] == ["src/real.py"]

    registry = ToolRegistry(tmp_path, ApprovalManager(), approval_mode="turbo")
    list_res = await registry.execute_tool("list_files", {"directory": "."})
    assert list_res.output.splitlines() == ["src/real.py"]
