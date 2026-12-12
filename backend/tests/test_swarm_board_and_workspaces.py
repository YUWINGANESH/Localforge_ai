"""Unit & integration tests for the SQLite SwarmBoard and isolated SwarmWorkspaceManager."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app.database.sqlite_store import SQLiteStore
from app.security.approval_manager import ApprovalManager
from app.swarm.board import SwarmBoard
from app.swarm.workspace_manager import SwarmWorkspaceManager


@pytest.mark.asyncio
async def test_swarm_board_persistence_mentions_and_event_wakeup(tmp_path: Path):
    db_path = tmp_path / "swarm.db"
    store = SQLiteStore(db_path)
    store.create_swarm("sw1", "sess1", "Test Swarm", "Build feature", str(tmp_path), "deepseek:deepseek-chat")
    board = SwarmBoard(store)

    m1 = await board.post_message("sw1", "coordinator", "@worker-1 implement math.py #0 and post [done] when finished")
    assert m1.seq == 1
    assert m1.mentions == ["worker-1"]
    assert m1.is_done is False

    # Start a sleeper awaiting a [done] message (event-driven, no polling)
    waiter = asyncio.create_task(
        board.wait_for_messages("sw1", since_seq=1, require_done=True, ignore_sender="coordinator", timeout=3.0)
    )
    await asyncio.sleep(0.05)
    assert not waiter.done()

    # Non-done message should not wake require_done=True waiter
    m2 = await board.post_message("sw1", "worker-1", "Working on #1")
    assert m2.seq == 2
    assert m2.refs == [1]
    await asyncio.sleep(0.05)
    assert not waiter.done()

    # Posting [done] wakes the waiter immediately
    m3 = await board.post_message("sw1", "worker-1", "@coordinator [done] Finished math.py ref #1")
    woken = await asyncio.wait_for(waiter, timeout=1.0)
    assert len(woken) == 1
    assert woken[0].seq == m3.seq == 3
    assert woken[0].is_done is True
    assert "coordinator" in woken[0].mentions

    # Verify persistence across fresh SQLiteStore instance
    store.close()
    reopened = SQLiteStore(db_path)
    rows = reopened.read_swarm_board("sw1")
    assert [r["seq"] for r in rows] == [1, 2, 3]
    reopened.close()


@pytest.mark.asyncio
async def test_parallel_isolated_workspaces_and_approval_gated_land(tmp_path: Path):
    # Initialize a sample workspace
    (tmp_path / "shared.py").write_text("VALUE = 1\n", encoding="utf-8")

    ws_mgr = SwarmWorkspaceManager(tmp_path, "sw_iso")
    h1 = ws_mgr.create_workspace("worker-1", mode="branch")
    h2 = ws_mgr.create_workspace("worker-2", mode="share")

    assert h1.path != tmp_path
    assert h2.path != tmp_path
    assert h1.path != h2.path

    # Workers edit/create separate files concurrently without touching main or each other
    (h1.path / "mod_a.py").write_text("def a(): return 1\n", encoding="utf-8")
    (h2.path / "shared.py").write_text("VALUE = 2\n", encoding="utf-8")

    assert not (tmp_path / "mod_a.py").exists()
    assert (tmp_path / "shared.py").read_text(encoding="utf-8") == "VALUE = 1\n"

    # Diff check
    diffs_1 = ws_mgr.diff_workspace("worker-1")
    assert len(diffs_1) == 1
    assert diffs_1[0].relative_path == "mod_a.py"
    assert diffs_1[0].conflict is False

    # Approval-gated landing: approve worker-1, reject worker-2
    mgr = ApprovalManager()

    async def auto_decide(req):
        approve = "worker-1" in req.description
        asyncio.create_task(mgr.resolve(req.id, approved=approve))

    res1 = await ws_mgr.land_workspace("worker-1", mgr, auto_approve=False, approval_notifier=auto_decide)
    res2 = await ws_mgr.land_workspace("worker-2", mgr, auto_approve=False, approval_notifier=auto_decide)

    assert res1.landed_files == ["mod_a.py"]
    assert res2.rejected_files == ["shared.py"]
    assert (tmp_path / "mod_a.py").exists()
    assert (tmp_path / "shared.py").read_text(encoding="utf-8") == "VALUE = 1\n"

    ws_mgr.cleanup_all()
    assert not h1.path.exists()
    assert not h2.path.exists()


@pytest.mark.asyncio
async def test_command_runner_windows_selector_loop_fallback(tmp_path: Path, monkeypatch):
    """Ensure CommandRunner falls back cleanly when asyncio.create_subprocess_shell raises NotImplementedError."""
    import asyncio as _asyncio

    from app.execution.command_runner import CommandRunner

    async def _raise_not_impl(*args, **kwargs):
        raise NotImplementedError()

    monkeypatch.setattr(_asyncio, "create_subprocess_shell", _raise_not_impl)
    runner = CommandRunner(tmp_path)
    res = await runner.execute_direct("echo fallback_ok")
    assert res.success is True
    assert "fallback_ok" in res.stdout


@pytest.mark.asyncio
async def test_land_workspace_skips_conflict_and_blocks_escape(tmp_path: Path):
    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / "app.py").write_text("v = 1\n", encoding="utf-8")

    ws_mgr = SwarmWorkspaceManager(ws, "sw_conf")
    handle = ws_mgr.create_workspace("worker-1", mode="share")

    # Main workspace evolves independently AND worker modifies the same file -> conflict=True
    (ws / "app.py").write_text("v = 99\n", encoding="utf-8")
    (handle.path / "app.py").write_text("v = 2\n", encoding="utf-8")

    mgr = ApprovalManager()
    land_res = await ws_mgr.land_workspace("worker-1", mgr, auto_approve=True)
    assert "app.py" in land_res.conflict_files
    assert land_res.landed_files == []
    assert any("conflicting" in err.lower() for err in land_res.errors)
    assert (ws / "app.py").read_text(encoding="utf-8") == "v = 99\n"

    # Verify sibling directory prefix cannot satisfy is_relative_to
    sibling = tmp_path / "repo_evil" / "pwn.py"
    assert not sibling.resolve().is_relative_to(ws.resolve())
    ws_mgr.cleanup_all()


def test_approval_policy_manual_auto_turbo():
    from app.schemas.approval import OperationType
    from app.security.approval_policy import resolve_approval_mode, should_require_approval

    assert resolve_approval_mode(None, auto_approve=False, fallback_mode="auto") == "auto"
    assert resolve_approval_mode(None, auto_approve=True, fallback_mode="manual") == "turbo"
    assert resolve_approval_mode("manual", auto_approve=True, fallback_mode="turbo") == "manual"

    # Manual asks on every mutating or execution operation
    assert should_require_approval("manual", OperationType.CREATE_FILE, relative_path="app.py") is True
    assert should_require_approval("manual", OperationType.EXECUTE_COMMAND, tool_name="run_checks", command="ruff check .") is True

    # Auto permits safe code edits and test/lint checks, but guards deletions, .env, conflicts, and risky shell cmds
    assert should_require_approval("auto", OperationType.CREATE_FILE, relative_path="backend/main.py") is False
    assert should_require_approval("auto", OperationType.EDIT_FILE, relative_path="backend/.env") is True
    assert should_require_approval("auto", OperationType.DELETE_FILE, relative_path="backend/main.py") is True
    assert should_require_approval("auto", OperationType.INSTALL_DEPENDENCY, tool_name="install_dependencies") is True
    assert should_require_approval("auto", OperationType.CREATE_FILE, relative_path="x.py", is_conflict=True) is True
    assert should_require_approval("auto", OperationType.EXECUTE_COMMAND, tool_name="run_checks", command="pytest -q") is False
    assert should_require_approval("auto", OperationType.EXECUTE_COMMAND, tool_name="shell", command="rm -rf tmp") is True

    # Turbo proceeds inside workspace
    assert should_require_approval("turbo", OperationType.CREATE_FILE, relative_path="backend/main.py") is False
    assert should_require_approval("turbo", OperationType.DELETE_FILE, relative_path="backend/main.py") is False
    assert should_require_approval("turbo", OperationType.INSTALL_DEPENDENCY, tool_name="install_dependencies") is False


@pytest.mark.asyncio
async def test_swarm_board_separates_incomplete_from_done(tmp_path: Path):
    db_path = tmp_path / "board_inc.db"
    store = SQLiteStore(db_path)
    store.create_swarm("sw_inc", "sess_inc", "Incomplete Test", "Goal", str(tmp_path), "deepseek:deepseek-chat")
    board = SwarmBoard(store)

    strict_waiter = asyncio.create_task(
        board.wait_for_messages("sw_inc", since_seq=0, require_done=True, ignore_sender="coordinator", timeout=0.4)
    )
    coord_waiter = asyncio.create_task(
        board.wait_for_messages(
            "sw_inc",
            since_seq=0,
            require_done=True,
            wake_on_incomplete=True,
            ignore_sender="coordinator",
            timeout=1.5,
        )
    )
    await asyncio.sleep(0.05)

    # Even if [done] is paired with [incomplete], is_done must be False
    m_inc = await board.post_message("sw_inc", "worker-1", "@coordinator [incomplete] Step limit reached")
    assert m_inc.is_done is False

    m_mixed = await board.post_message("sw_inc", "worker-2", "@coordinator [done] [INCOMPLETE - aborted]")
    assert m_mixed.is_done is False

    woken_coord = await asyncio.wait_for(coord_waiter, timeout=1.0)
    assert len(woken_coord) >= 1
    assert woken_coord[0].is_done is False

    # Strict require_done=True without wake_on_incomplete must NOT wake on [incomplete]
    woken_strict = await strict_waiter
    assert woken_strict == []
    store.close()



