"""Tests for R1 Phase State Machine, R4 Pre-Flight/Reserve/Finalizer, R5 Recovery/Land, and R6 Swarm Memory DI."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from app.api.assistant import assistant_stream
from app.api.swarm import run_swarm
from app.config.settings import Settings, get_settings
from app.database.sqlite_store import SQLiteStore, get_sqlite_store
from app.llm.base import StreamDelta, TokenUsage
from app.llm.router import LLMRouter
from app.main import app
from app.memory.project_memory import MemoryService, get_memory_service
from app.memory.session_manager import SessionManager, get_session_manager
from app.security.approval_manager import ApprovalManager, get_approval_manager
from app.swarm import SwarmBoard, SwarmCoordinator, get_swarm_board
from app.swarm.phase_machine import TurnOutcome, WorkerPhase, WorkerPhaseTracker
from app.swarm.preflight import build_preflight_context_pack, build_surgical_recovery_brief
from app.swarm.workspace_manager import SwarmWorkspaceManager, _is_temp_probe_file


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


def test_phase_tracker_transitions_and_wakeup_reset():
    tracker = WorkerPhaseTracker(role="Backend Engineer")
    assert tracker.phase == WorkerPhase.EXPLORE

    # 6 novel read turns in EXPLORE are permitted with zero nudges
    for _ in range(6):
        res = tracker.record_turn(TurnOutcome(novel_read_units=3))
        assert res.nudge_message == ""
        assert res.abort_reason == ""

    # Turn 7 novel read exceeds explore_read_turn_budget=6 -> planning checkpoint
    res7 = tracker.record_turn(TurnOutcome(novel_read_units=1))
    assert "EXPLORE checkpoint" in res7.nudge_message
    assert tracker.warning_count == 0
    assert res7.abort_reason == ""

    # Edit transitions EXPLORE -> EDIT and clears warning_count
    res_edit = tracker.record_turn(TurnOutcome(has_mutation=True))
    assert res_edit.previous_phase == WorkerPhase.EXPLORE
    assert res_edit.new_phase == WorkerPhase.EDIT
    assert tracker.warning_count == 0

    # Failing check transitions EDIT -> FIX
    res_chk_fail = tracker.record_turn(TurnOutcome(has_check=True, check_failed=True))
    assert res_chk_fail.new_phase == WorkerPhase.FIX

    # Passing check transitions FIX -> VERIFY
    res_chk_ok = tracker.record_turn(TurnOutcome(has_check=True, check_failed=False))
    assert res_chk_ok.new_phase == WorkerPhase.VERIFY

    # 3 consecutive identical failing turns -> ABORTED
    for i in range(3):
        r = tracker.record_turn(
            TurnOutcome(all_failed_identical=(i > 0)),
            failed_sigs=("edit_file:bad",),
        )
    assert r.new_phase == WorkerPhase.ABORTED
    assert "identical failing" in r.abort_reason

    # Wakeup resets stall/warning counters and phase
    tracker.reset_on_wakeup()
    assert tracker.phase == WorkerPhase.EXPLORE
    assert tracker.no_progress_turns == 0
    assert tracker.warning_count == 0
    assert tracker.consecutive_identical_failed_sigs == 0


@pytest.mark.asyncio
async def test_parallel_12_reads_in_2_turns_zero_warnings_or_aborts(tmp_path: Path):
    for i in range(12):
        (tmp_path / f"mod_{i}.py").write_text(f"VAL_{i} = {i}\n", encoding="utf-8")

    class _ParallelReaderRouter(LLMRouter):
        def __init__(self, settings: Settings):
            super().__init__(settings=settings)
            self.coord_step = 0
            self.worker_step = 0
            self.worker_histories: list[list[dict]] = []

        async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
            sys_msg = str(messages[0].get("content") or "")
            usage = TokenUsage(input_tokens=30, output_tokens=10)
            if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
                self.coord_step += 1
                if self.coord_step == 1:
                    yield StreamDelta(
                        tool_calls=[
                            {"id": "a1", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "par-reader", "role": "Engineer", "brief": "Read 12 files and create summary.py", "workspace": "inherit"}}},
                            {"id": "w1", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                        ],
                        usage=usage,
                    )
                    return
                yield StreamDelta(text="Done.", usage=usage)
                return

            self.worker_step += 1
            self.worker_histories.append([dict(m) for m in messages])
            if self.worker_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {"id": f"r1_{i}", "type": "function", "function": {"name": "read_file", "arguments": {"path": f"mod_{i}.py"}}}
                        for i in range(6)
                    ],
                    usage=usage,
                )
                return
            if self.worker_step == 2:
                yield StreamDelta(
                    tool_calls=[
                        {"id": f"r2_{i}", "type": "function", "function": {"name": "read_file", "arguments": {"path": f"mod_{i}.py"}}}
                        for i in range(6, 12)
                    ],
                    usage=usage,
                )
                return
            if self.worker_step == 3:
                yield StreamDelta(
                    tool_calls=[{"id": "c1", "type": "function", "function": {"name": "create_file", "arguments": {"path": "summary.py", "content": "OK = True\n"}}}],
                    usage=usage,
                )
                return
            yield StreamDelta(
                tool_calls=[{"id": "pm", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] read 12 files"}}}],
                usage=usage,
            )

    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "par12.db")
    router = _ParallelReaderRouter(settings)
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
        max_worker_steps=10,
    )
    events = [ev async for ev in coord.run_stream("Read 12 files", session_id="s_p12", swarm_id="sw_p12")]
    assert any("event: done" in e for e in events)
    assert (tmp_path / "summary.py").exists()

    logs = store.get_swarm_logs("sw_p12", member_name="par-reader")
    assert not any(e["event_type"] == "loop_abort" for e in logs)
    assert any(
        e["event_type"] == "phase_transition"
        and e["payload"]["from_phase"] == "EXPLORE"
        and e["payload"]["to_phase"] == "EDIT"
        for e in logs
    )
    # No warnings injected across the 2 parallel read turns
    for hist in router.worker_histories:
        for m in hist:
            assert "EXPLORE checkpoint" not in str(m.get("content") or "")
            assert "STOP reading" not in str(m.get("content") or "")
    store.close()


@pytest.mark.asyncio
async def test_fix_cycle_check_failures_do_not_increment_consecutive_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from app.tools.registry import ToolRegistry, ToolResult

    (tmp_path / "logic.py").write_text("BUG_COUNT = 5\n", encoding="utf-8")
    remaining_bugs = {"n": 5}

    async def fake_run_checks(self, args):
        ok = remaining_bugs["n"] <= 0
        return ToolResult(
            success=ok,
            tool_name="run_checks",
            output="5 passed" if ok else "",
            error=None if ok else f"FAILED: {remaining_bugs['n']} bug(s) remain",
        )

    monkeypatch.setattr(ToolRegistry, "_tool_run_checks", fake_run_checks)

    class _FiveCheckCyclesRouter(LLMRouter):
        def __init__(self, settings: Settings):
            super().__init__(settings=settings)
            self.coord_step = 0
            self.worker_step = 0

        async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
            sys_msg = str(messages[0].get("content") or "")
            usage = TokenUsage(input_tokens=30, output_tokens=10)
            if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
                self.coord_step += 1
                if self.coord_step == 1:
                    yield StreamDelta(
                        tool_calls=[
                            {"id": "a1", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "fixer", "role": "Logic Fixer", "brief": "Fix logic.py", "workspace": "inherit"}}},
                            {"id": "w1", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                        ],
                        usage=usage,
                    )
                    return
                yield StreamDelta(text="All fixed.", usage=usage)
                return

            # 5 consecutive failing check -> search -> edit cycles (would abort at 5 under old consecutive_failures!)
            self.worker_step += 1
            cycle = (self.worker_step - 1) // 3
            phase = (self.worker_step - 1) % 3
            if cycle < 5:
                if phase == 0:
                    yield StreamDelta(
                        tool_calls=[{"id": f"chk_{self.worker_step}", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "logic.py"}}}],
                        usage=usage,
                    )
                    return
                if phase == 1:
                    yield StreamDelta(
                        tool_calls=[{"id": f"sc_{self.worker_step}", "type": "function", "function": {"name": "search_code", "arguments": {"query": "BUG_COUNT"}}}],
                        usage=usage,
                    )
                    return
                old_n = remaining_bugs["n"]
                remaining_bugs["n"] -= 1
                new_n = remaining_bugs["n"]
                yield StreamDelta(
                    tool_calls=[{"id": f"ed_{self.worker_step}", "type": "function", "function": {"name": "edit_file", "arguments": {"path": "logic.py", "target": f"BUG_COUNT = {old_n}", "replacement": f"BUG_COUNT = {new_n}"}}}],
                    usage=usage,
                )
                return
            if self.worker_step == 16:
                yield StreamDelta(
                    tool_calls=[{"id": "chk_ok", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "logic.py"}}}],
                    usage=usage,
                )
                return
            yield StreamDelta(
                tool_calls=[{"id": "pm", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] fixed all 5 bugs"}}}],
                usage=usage,
            )

    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "fix5.db")
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=_FiveCheckCyclesRouter(settings),
        settings=settings,
        store=store,
        board=SwarmBoard(store),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="turbo",
        max_coordinator_steps=6,
        max_worker_steps=25,
    )
    events = [ev async for ev in coord.run_stream("Fix 5 bugs", session_id="s_f5", swarm_id="sw_f5")]
    assert any("event: done" in e for e in events)
    assert "BUG_COUNT = 0" in (tmp_path / "logic.py").read_text(encoding="utf-8")
    msgs = store.read_swarm_board("sw_f5")
    assert any(m["sender"] == "fixer" and m["is_done"] for m in msgs)
    store.close()


@pytest.mark.asyncio
async def test_wakeup_last_seq_seen_and_surgical_recovery_injection(tmp_path: Path):
    (tmp_path / "service.py").write_text(
        "TARGET_THRESHOLD = 42\n\ndef calculate_metric(val: int) -> int:\n    return val * 2\n",
        encoding="utf-8",
    )

    class _StallAndReviveRouter(LLMRouter):
        def __init__(self, settings: Settings):
            super().__init__(settings=settings)
            self.coord_step = 0
            self.worker_step = 0
            self.revived_prompts: list[str] = []

        async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
            sys_msg = str(messages[0].get("content") or "")
            usage = TokenUsage(input_tokens=30, output_tokens=10)
            if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
                self.coord_step += 1
                if self.coord_step == 1:
                    yield StreamDelta(
                        tool_calls=[
                            {"id": "a1", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "dev", "role": "Engineer", "brief": "Update TARGET_THRESHOLD in service.py", "workspace": "branch"}}},
                            {"id": "w1", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                        ],
                        usage=usage,
                    )
                    return
                if self.coord_step == 2:
                    # Worker stalled with [incomplete]; revive it via @mention
                    yield StreamDelta(
                        tool_calls=[
                            {"id": "p1", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@dev please finish editing service.py"}}},
                            {"id": "w2", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                        ],
                        usage=usage,
                    )
                    return
                yield StreamDelta(text="Completed after surgical revival.", usage=usage)
                return

            self.worker_step += 1
            if self.worker_step <= 3:
                # Repeated missing edit -> triggers loop_abort at step 3 + builds surgical recovery brief
                yield StreamDelta(
                    tool_calls=[{"id": f"bad_{self.worker_step}", "type": "function", "function": {"name": "edit_file", "arguments": {"path": "missing.py", "target": "a", "replacement": "b"}}}],
                    usage=usage,
                )
                return
            if self.worker_step == 4:
                self.revived_prompts.append(str(messages[-1].get("content") or ""))
                yield StreamDelta(
                    tool_calls=[{"id": "ok_ed", "type": "function", "function": {"name": "edit_file", "arguments": {"path": "service.py", "target": "TARGET_THRESHOLD = 42", "replacement": "TARGET_THRESHOLD = 99"}}}],
                    usage=usage,
                )
                return
            yield StreamDelta(
                tool_calls=[{"id": "pm", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] updated TARGET_THRESHOLD"}}}],
                usage=usage,
            )

    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "revive_rec.db")
    router = _StallAndReviveRouter(settings)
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
        max_worker_steps=10,
    )
    events = [ev async for ev in coord.run_stream("Revive stalled worker", session_id="s_rr", swarm_id="sw_rr")]
    assert any("event: done" in e for e in events)
    assert router.worker_step == 5  # Delivered wakeup once, not duplicated
    assert router.revived_prompts
    assert "[SURGICAL RECOVERY BRIEF]" in router.revived_prompts[0]
    assert "TARGET_THRESHOLD" in router.revived_prompts[0]
    assert "ZERO-READ" not in router.revived_prompts[0].upper()
    assert "TARGET_THRESHOLD = 99" in (tmp_path / "service.py").read_text(encoding="utf-8")
    store.close()


def test_preflight_context_pack_and_surgical_recovery_helpers(tmp_path: Path):
    (tmp_path / "backend" / "app").mkdir(parents=True)
    (tmp_path / "backend" / "tests").mkdir(parents=True)
    big_py = tmp_path / "backend" / "app" / "routes.py"
    big_py.write_text(
        "from fastapi import APIRouter\n"
        "from pydantic import BaseModel\n\n"
        "router = APIRouter()\n\n"
        "class ItemPayload(BaseModel):\n"
        "    name: str\n\n"
        "@router.get('/items')\n"
        "def list_items():\n"
        + ("    x = 1\n" * 260)
        + "    return []\n",
        encoding="utf-8",
    )
    (tmp_path / "backend" / "tests" / "test_routes.py").write_text("def test_items():\n    assert True\n", encoding="utf-8")

    store = SQLiteStore(tmp_path / "mem.db")
    mem = MemoryService(store=store)
    mem.add_project_convention(str(tmp_path), "Use snake_case for API schemas")
    mem.record_episode(str(tmp_path), "verified_command", "pytest backend/tests", "passes cleanly")

    pack = build_preflight_context_pack(
        tmp_path,
        "Update backend/app/routes.py and add backend/app/new_helper.py",
        "Add item endpoint",
        memory_service=mem,
    )
    assert "[PRE-FLIGHT CONTEXT PACK]" in pack
    assert "`backend/app/routes.py`: EXISTS (271 lines)" in pack
    assert "`backend/app/new_helper.py`: NEW FILE" in pack
    assert "ItemPayload" in pack
    assert "test_routes.py" in pack
    assert "Use snake_case for API schemas" in pack
    assert "ZERO-READ" not in pack.upper()

    tb = (
        'Traceback (most recent call last):\n'
        f'  File "{big_py}", line 10, in list_items\n'
        "AssertionError: expected non-empty\n"
    )
    rec = build_surgical_recovery_brief(
        tmp_path,
        "Fix list_items in backend/app/routes.py",
        error_reason="AssertionError in list_items",
        last_command_output=tb,
        touched_files=[],
        read_files=["backend/app/routes.py"],
    )
    assert "[SURGICAL RECOVERY BRIEF]" in rec
    assert "AssertionError" in rec
    assert "[SYMBOL OUTLINE]" in rec
    assert "list_items" in rec
    assert "ZERO-READ" not in rec.upper()
    store.close()


@pytest.mark.asyncio
async def test_landing_reserve_blocks_swarm_add_and_allows_land_checks(tmp_path: Path):
    class _ReserveRouter(LLMRouter):
        def __init__(self, settings: Settings):
            super().__init__(settings=settings)
            self.coord_step = 0
            self.reserve_notice_seen = False
            self.late_add_obs = ""

        async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
            sys_msg = str(messages[0].get("content") or "")
            usage = TokenUsage(input_tokens=30, output_tokens=10)
            if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
                if tools is None:
                    yield StreamDelta(text="## What Was Built\n- out.txt\n\n## How to Run This Project\n- ok", usage=usage)
                    return
                self.coord_step += 1
                if any("[LANDING & VERIFICATION RESERVE ACTIVE]" in str(m.get("content") or "") for m in messages):
                    self.reserve_notice_seen = True
                for m in messages:
                    if m.get("role") == "tool" and m.get("name") == "swarm_add" and "LANDING RESERVE ACTIVE" in str(m.get("content") or ""):
                        self.late_add_obs = str(m.get("content") or "")
                if self.coord_step == 1:
                    yield StreamDelta(
                        tool_calls=[
                            {"id": "a1", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "w1", "role": "Dev", "brief": "Write out.txt", "workspace": "branch"}}},
                            {"id": "w1", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                        ],
                        usage=usage,
                    )
                    return
                if self.coord_step < 5:
                    yield StreamDelta(
                        tool_calls=[{"id": f"st_{self.coord_step}", "type": "function", "function": {"name": "swarm_status", "arguments": {}}}],
                        usage=usage,
                    )
                    return
                if self.coord_step == 5:
                    # Step 5 of 14 -> steps_remaining = 10 == reserve -> swarm_add MUST be blocked, swarm_land MUST work!
                    yield StreamDelta(
                        tool_calls=[
                            {"id": "late_add", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "w2", "role": "Dev", "brief": "Too late", "workspace": "branch"}}},
                            {"id": "land1", "type": "function", "function": {"name": "swarm_land", "arguments": {"name": "w1"}}},
                        ],
                        usage=usage,
                    )
                    return
                yield StreamDelta(text="Wrapped up inside reserve.", usage=usage)
                return

            yield StreamDelta(
                tool_calls=[
                    {"id": "cf", "type": "function", "function": {"name": "create_file", "arguments": {"path": "out.txt", "content": "done\n"}}},
                    {"id": "pm", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] wrote out.txt"}}},
                ],
                usage=usage,
            )

    settings = Settings(
        workspace_root=str(tmp_path),
        active_provider="deepseek",
        active_model="deepseek-chat",
        swarm_coord_landing_reserve_steps=10,
    )
    store = SQLiteStore(tmp_path / "reserve.db")
    router = _ReserveRouter(settings)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=SwarmBoard(store),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="auto",
        max_coordinator_steps=14,
        max_worker_steps=6,
    )
    events = [ev async for ev in coord.run_stream("Test reserve", session_id="s_res", swarm_id="sw_res")]
    assert any("event: done" in e for e in events)
    assert router.reserve_notice_seen is True
    assert "LANDING RESERVE ACTIVE" in router.late_add_obs
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "done\n"
    members = {m["name"]: m for m in store.get_swarm_members("sw_res")}
    assert "w2" not in members
    store.close()


@pytest.mark.asyncio
async def test_finalizer_on_normal_prose_exit_lands_checks_and_records_memory(tmp_path: Path):
    class _NormalProseExitRouter(LLMRouter):
        def __init__(self, settings: Settings):
            super().__init__(settings=settings)
            self.coord_step = 0

        async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
            sys_msg = str(messages[0].get("content") or "")
            usage = TokenUsage(input_tokens=30, output_tokens=10)
            if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
                self.coord_step += 1
                if self.coord_step == 1:
                    yield StreamDelta(
                        tool_calls=[
                            {"id": "u1", "type": "function", "function": {"name": "update_steps", "arguments": {"steps": [{"title": "Create calc.py and tests", "status": "in_progress"}, {"title": "Land and verify", "status": "pending"}]}}},
                            {"id": "a1", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "builder", "role": "Dev", "brief": "Create calc.py and test_calc.py", "workspace": "branch"}}},
                            {"id": "w1", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                        ],
                        usage=usage,
                    )
                    return
                # Coordinator exits early via prose WITHOUT calling swarm_land or run_checks!
                yield StreamDelta(text="All tasks delegated and finished.", usage=usage)
                return

            yield StreamDelta(
                tool_calls=[
                    {"id": "c1", "type": "function", "function": {"name": "create_file", "arguments": {"path": "calc.py", "content": "def add(a: int, b: int) -> int:\n    return a + b\n"}}},
                    {"id": "c2", "type": "function", "function": {"name": "create_file", "arguments": {"path": "test_calc.py", "content": "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"}}},
                    {"id": "pm", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] created calc.py and test_calc.py"}}},
                ],
                usage=usage,
            )

    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "norm_fin.db")
    mem = MemoryService(store=store)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=_NormalProseExitRouter(settings),
        settings=settings,
        store=store,
        board=SwarmBoard(store),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        memory_service=mem,
        approval_mode="auto",
        max_coordinator_steps=8,
        max_worker_steps=6,
    )
    events = _parse_sse([ev async for ev in coord.run_stream("Build calc", session_id="s_nf", swarm_id="sw_nf")])
    assert any(n == "done" and d.get("status") == "completed" for n, d in events)

    # Finalizer landed both files and ran targeted checks on normal prose exit
    assert (tmp_path / "calc.py").exists()
    assert (tmp_path / "test_calc.py").exists()
    sw = store.get_swarm("sw_nf")
    assert sw is not None
    assert all(s["status"] == "done" for s in sw["steps"])

    report_ev = [d for n, d in events if n == "report"][-1]
    assert "calc.py" in report_ev["files_created"]
    assert any("pytest" in c and "pass" in c for c in report_ev["tests_performed"])

    # Persistent memory episodes were recorded automatically
    eps = mem.get_episodes(workspace_root=str(tmp_path))
    assert any(e["kind"] == "verified_command" for e in eps)
    assert any(e["kind"] == "swarm_outcome" for e in eps)
    store.close()


@pytest.mark.asyncio
async def test_temp_probe_rejection_all_extensions_and_three_way_merge(tmp_path: Path):
    for bad_name in ("_tmp_out.txt", "_probe_data.json", "_tmp_script.py", "sub/_probe_notes.md"):
        assert _is_temp_probe_file(bad_name) is True
    for ok_name in ("tmp_keep.py", "probe_report.json", "backend/app/main.py"):
        assert _is_temp_probe_file(ok_name) is False

    (tmp_path / "shared.py").write_text("A = 1\nB = 2\nC = 3\n", encoding="utf-8")
    mgr = SwarmWorkspaceManager(tmp_path, "sw_land_safe")
    h = mgr.create_workspace("w1", mode="branch")

    # Worker edits line 3 and creates multi-extension scratch files
    (h.path / "shared.py").write_text("A = 1\nB = 2\nC = 30\n", encoding="utf-8")
    (h.path / "_tmp_scratch.txt").write_text("scratch\n", encoding="utf-8")
    (h.path / "_probe_dump.json").write_text("{}\n", encoding="utf-8")

    # Main workspace edits disjoint line 1 -> 3-way merge should succeed cleanly!
    (tmp_path / "shared.py").write_text("A = 10\nB = 2\nC = 3\n", encoding="utf-8")

    land_res = await mgr.land_workspace("w1", ApprovalManager(), approval_mode="auto")
    assert "shared.py" in land_res.landed_files
    assert "_tmp_scratch.txt" in land_res.rejected_files
    assert "_probe_dump.json" in land_res.rejected_files
    assert (tmp_path / "shared.py").read_text(encoding="utf-8") == "A = 10\nB = 2\nC = 30\n"
    assert not (tmp_path / "_tmp_scratch.txt").exists()
    assert not (tmp_path / "_probe_dump.json").exists()
    mgr.cleanup_all()


@pytest.mark.asyncio
async def test_swarm_memory_isolation_and_production_di_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 1. Verify production route functions declare Depends(get_memory_service)
    sig_swarm = inspect.signature(run_swarm)
    assert "memory_service" in sig_swarm.parameters
    assert sig_swarm.parameters["memory_service"].default.dependency is get_memory_service

    sig_asst = inspect.signature(assistant_stream)
    assert "memory_service" in sig_asst.parameters
    assert sig_asst.parameters["memory_service"].default.dependency is get_memory_service

    # 2. Verify SwarmCoordinator isolates temp store from global get_memory_service()
    class _SpyGlobalMem:
        def __init__(self):
            self.called = False

        def get_compact_prompt_memory(self, *args, **kwargs):
            self.called = True
            return "LEAKED"

        def record_episode(self, *args, **kwargs):
            self.called = True

    spy = _SpyGlobalMem()
    monkeypatch.setattr("app.memory.project_memory._global_memory_service", spy)

    iso_store = SQLiteStore(tmp_path / "isolated.db")
    iso_mem = MemoryService(store=iso_store)
    iso_mem.add_project_convention(str(tmp_path), "ISOLATED_CONVENTION_TOKEN")

    class _CheckCoordMemRouter(LLMRouter):
        def __init__(self, settings: Settings):
            super().__init__(settings=settings)
            self.coord_prompts: list[str] = []

        async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
            self.coord_prompts.append(str(messages[1].get("content") or ""))
            yield StreamDelta(text="Done.", usage=TokenUsage(input_tokens=10, output_tokens=5))

    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    router = _CheckCoordMemRouter(settings)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=iso_store,
        board=SwarmBoard(iso_store),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=iso_store),
    )
    _ = [ev async for ev in coord.run_stream("Verify isolation", session_id="s_iso", swarm_id="sw_iso")]
    assert spy.called is False
    assert router.coord_prompts and "ISOLATED_CONVENTION_TOKEN" in router.coord_prompts[0]
    iso_store.close()

    # 3. Verify /api/swarm/run uses injected memory_service override end-to-end
    api_store = SQLiteStore(tmp_path / "api_mem.db")
    api_mem = MemoryService(store=api_store)
    api_mem.add_project_convention(str(tmp_path), "API_DI_CONVENTION_TOKEN")
    api_router = _CheckCoordMemRouter(settings)

    monkeypatch.setattr("app.api.swarm.LLMRouter", lambda settings, ollama_client: api_router)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_sqlite_store] = lambda: api_store
    app.dependency_overrides[get_session_manager] = lambda: SessionManager(store=api_store)
    app.dependency_overrides[get_approval_manager] = lambda: ApprovalManager()
    app.dependency_overrides[get_swarm_board] = lambda: SwarmBoard(api_store)
    app.dependency_overrides[get_memory_service] = lambda: api_mem
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            res = await client.post("/api/swarm/run", json={"session_id": "s_api_di", "goal": "Check DI", "auto_approve": True})
            assert res.status_code == 200
            assert "event: done" in res.text
        assert api_router.coord_prompts and "API_DI_CONVENTION_TOKEN" in api_router.coord_prompts[0]
    finally:
        app.dependency_overrides.clear()
        api_store.close()


def test_finalizer_selects_nearest_typescript_projects(tmp_path: Path):
    from app.swarm.orchestrator import _detect_workspace_check_targets

    for project in (tmp_path, tmp_path / "extension", tmp_path / "packages" / "ui"):
        project.mkdir(parents=True, exist_ok=True)
        (project / "tsconfig.json").write_text("{}", encoding="utf-8")
    targets = _detect_workspace_check_targets(
        tmp_path, ["extension/src/a.ts", "extension/src/b.ts", "packages/ui/view.tsx"]
    )
    assert targets["tsc_targets"] == ["extension", "packages/ui"]


def test_truncated_reads_leave_omitted_ranges_available(tmp_path: Path):
    from app.swarm.orchestrator import _MemberRuntime, _record_read_spans_from_output, _truncate_observation

    worker = _MemberRuntime("dev", "Dev", "", "", "working", "inherit", str(tmp_path), None, "")
    args = {"path": "large.py"}
    output = "File: large.py (Lines 1-400 of 1685)\n" + "line\n" * 400
    clipped = _truncate_observation(output, "read_file", args, 500)
    assert _record_read_spans_from_output(worker, "read_file", args, clipped, 1) == 1
    assert _record_read_spans_from_output(worker, "read_file", args, clipped, 2) == 0
    assert not worker.seen_read_ranges
    assert _record_read_spans_from_output(worker, "read_file", args, output, 3) == 1
    assert _record_read_spans_from_output(worker, "read_file", args, output, 4) == 0
