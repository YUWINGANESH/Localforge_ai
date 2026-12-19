"""Regression tests for SwarmCoordinator harness fixes (loop guards, step limit, swarm_land, cache)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.config.settings import Settings
from app.database.sqlite_store import SQLiteStore
from app.llm.base import StreamDelta, TokenUsage
from app.llm.router import LLMRouter
from app.memory.session_manager import SessionManager
from app.security.approval_manager import ApprovalManager
from app.swarm import SwarmBoard, SwarmCoordinator
from app.swarm.orchestrator import COORDINATOR_SYSTEM_PROMPT, READ_ONLY_WORKER_TOOLS


def test_read_board_excluded_from_readonly_worker_tools_and_prompt_hardened():
    assert "read_board" not in READ_ONLY_WORKER_TOOLS
    assert "Coordinator of a LocalForge-AI 3.0" in COORDINATOR_SYSTEM_PROMPT
    assert "export default" in COORDINATOR_SYSTEM_PROMPT
    assert "[incomplete]" in COORDINATOR_SYSTEM_PROMPT
    assert "run_checks" in COORDINATOR_SYSTEM_PROMPT


class _ReadOnlyNudgeAndRecoveryRouter(LLMRouter):
    """Drives a worker past the 6-turn explore read budget, verifies phase nudge, and tests edit reset vs abort."""

    def __init__(self, settings: Settings, *, recover_on_nudge: bool):
        super().__init__(settings=settings)
        self.recover_on_nudge = recover_on_nudge
        self.coord_step = 0
        self.worker_step = 0
        self.worker_histories: list[list[dict]] = []

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=40, output_tokens=15, cost_usd=0.0001)

        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            self.coord_step += 1
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "swarm_add",
                                "arguments": {"name": "reader", "role": "Engineer", "brief": "Update target.py", "workspace": "inherit"},
                            },
                        },
                        {"id": "c2", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            if self.coord_step == 2:
                yield StreamDelta(
                    tool_calls=[{"id": "c3", "type": "function", "function": {"name": "swarm_kill", "arguments": {"name": "reader"}}}],
                    usage=usage,
                )
                return
            yield StreamDelta(text="Done.", usage=usage)
            return

        self.worker_step += 1
        self.worker_histories.append([dict(m) for m in messages])

        # Turns 1..7: 1 distinct read_file per turn (Turn 7 exceeds explore_read_turn_budget=6 -> issues phase nudge)
        if self.worker_step <= 7:
            yield StreamDelta(
                tool_calls=[
                    {"id": f"r_{self.worker_step}", "type": "function", "function": {"name": "read_file", "arguments": {"path": f"f{self.worker_step - 1}.txt"}}}
                ],
                usage=usage,
            )
            return

        if not self.recover_on_nudge:
            # Three stalled turns after the checkpoint.
            yield StreamDelta(
                tool_calls=[
                    {"id": f"r_{self.worker_step}", "type": "function", "function": {"name": "read_file", "arguments": {"path": "f0.txt"}}},
                ],
                usage=usage,
            )
            return

        # Turn 8 (recover): failed edit does not count as progress
        if self.worker_step == 8:
            yield StreamDelta(
                tool_calls=[
                    {
                        "id": "e_fail",
                        "type": "function",
                        "function": {"name": "edit_file", "arguments": {"path": "nonexistent.py", "target": "a", "replacement": "b"}},
                    }
                ],
                usage=usage,
            )
            return

        # Turn 9: 4 parallel reads (allowed freely without abort)
        if self.worker_step == 9:
            yield StreamDelta(
                tool_calls=[
                    {"id": f"r4_{i}", "type": "function", "function": {"name": "read_file", "arguments": {"path": f"g{i}.txt"}}}
                    for i in range(4)
                ],
                usage=usage,
            )
            return

        # Turn 10: create_file + [done]
        if self.worker_step == 10:
            yield StreamDelta(
                tool_calls=[
                    {"id": "w_ok", "type": "function", "function": {"name": "create_file", "arguments": {"path": "target.py", "content": "x = 1\n"}}}
                ],
                usage=usage,
            )
            return

        yield StreamDelta(
            tool_calls=[{"id": "w_done", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] created target.py"}}}],
            usage=usage,
        )


@pytest.mark.asyncio
async def test_readonly_nudge_delivered_before_abort_and_resets_on_fresh_reads(tmp_path: Path):
    for i in range(10):
        (tmp_path / f"f{i}.txt").write_text(f"file {i}\n", encoding="utf-8")
    for i in range(4):
        (tmp_path / f"g{i}.txt").write_text(f"gfile {i}\n", encoding="utf-8")

    # 1) Recovery path: 7 read turns -> receives phase nudge -> fresh reads reset warnings -> finishes [done]
    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store_ok = SQLiteStore(tmp_path / "ro_recover.db")
    router_ok = _ReadOnlyNudgeAndRecoveryRouter(settings, recover_on_nudge=True)
    coord_ok = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router_ok,
        settings=settings,
        store=store_ok,
        board=SwarmBoard(store_ok),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store_ok),
        approval_mode="turbo",
        max_coordinator_steps=6,
        max_worker_steps=15,
    )
    events_ok = [ev async for ev in coord_ok.run_stream("Recover after nudge", session_id="s1", swarm_id="sw_ro_ok")]
    assert any("event: done" in e for e in events_ok)
    # Turn 7 received zero nudges before Turn 7; Turn 8 saw the Turn-7 phase nudge
    assert len(router_ok.worker_histories) >= 8
    assert not any("EXPLORE checkpoint" in str(m.get("content") or "") for m in router_ok.worker_histories[6])
    assert any("EXPLORE checkpoint" in str(m.get("content") or "") for m in router_ok.worker_histories[7])
    assert (tmp_path / "target.py").read_text(encoding="utf-8") == "x = 1\n"
    msgs_ok = store_ok.read_swarm_board("sw_ro_ok")
    assert any(m["sender"] == "reader" and m["is_done"] for m in msgs_ok)
    store_ok.close()

    # 2) Non-recovery path: ignores phase nudges on turns 7, 8, 9 -> aborts cleanly with [incomplete]
    store_ab = SQLiteStore(tmp_path / "ro_abort.db")
    router_ab = _ReadOnlyNudgeAndRecoveryRouter(settings, recover_on_nudge=False)
    coord_ab = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router_ab,
        settings=settings,
        store=store_ab,
        board=SwarmBoard(store_ab),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store_ab),
        approval_mode="turbo",
        max_coordinator_steps=6,
        max_worker_steps=15,
    )
    events_ab = [ev async for ev in coord_ab.run_stream("Abort after nudge", session_id="s2", swarm_id="sw_ro_ab")]
    assert any("event: done" in e for e in events_ab)
    assert len(router_ab.worker_histories) == 10
    assert any("EXPLORE checkpoint" in str(m.get("content") or "") for m in router_ab.worker_histories[7])
    msgs_ab = store_ab.read_swarm_board("sw_ro_ab")
    assert any(m["sender"] == "reader" and "[incomplete]" in m["content"] and not m["is_done"] for m in msgs_ab)
    store_ab.close()


class _ReadBoardAndLoopBlockRouter(LLMRouter):
    """Ensures read_board and loop-blocked read repeats do not trip exploration abort."""

    def __init__(self, settings: Settings):
        super().__init__(settings=settings)
        self.coord_step = 0
        self.worker_step = 0

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=30, output_tokens=10, cost_usd=0.0001)

        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            self.coord_step += 1
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "swarm_add",
                                "arguments": {"name": "checker", "role": "Worker", "brief": "Check board and write out.txt", "workspace": "inherit"},
                            },
                        },
                        {"id": "c2", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            yield StreamDelta(text="Completed.", usage=usage)
            return

        self.worker_step += 1
        if self.worker_step == 1:
            # 5 read_board calls (with varying since_seq) + 4 read_file calls + 6 duplicate reads of f0.txt
            # Without fix: 5 + 4 + 2 = 11 >= 8 -> would abort! With fix: only 4 counted!
            calls = [
                {"id": f"rb_{i}", "type": "function", "function": {"name": "read_board", "arguments": {"since_seq": i}}}
                for i in range(5)
            ] + [
                {"id": f"rf_{i}", "type": "function", "function": {"name": "read_file", "arguments": {"path": f"f{i}.txt"}}}
                for i in range(4)
            ] + [
                {"id": f"dup_{i}", "type": "function", "function": {"name": "read_file", "arguments": {"path": "f0.txt"}}}
                for i in range(6)
            ]
            yield StreamDelta(tool_calls=calls, usage=usage)
            return
        if self.worker_step == 2:
            yield StreamDelta(
                tool_calls=[
                    {"id": "w1", "type": "function", "function": {"name": "create_file", "arguments": {"path": "out.txt", "content": "ok\n"}}},
                    {"id": "w2", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] wrote out.txt"}}},
                ],
                usage=usage,
            )
            return


@pytest.mark.asyncio
async def test_read_board_and_loop_blocked_reads_do_not_increment_readonly_counter(tmp_path: Path):
    for i in range(4):
        (tmp_path / f"f{i}.txt").write_text(f"data {i}\n", encoding="utf-8")

    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "rb_loop.db")
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=_ReadBoardAndLoopBlockRouter(settings),
        settings=settings,
        store=store,
        board=SwarmBoard(store),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="turbo",
        max_coordinator_steps=4,
        max_worker_steps=10,
    )
    events = [ev async for ev in coord.run_stream("Test read_board neutral", session_id="s_rb", swarm_id="sw_rb")]
    assert any("event: done" in e for e in events)
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "ok\n"
    msgs = store.read_swarm_board("sw_rb")
    assert any(m["sender"] == "checker" and m["is_done"] for m in msgs)
    store.close()


class _StepLimitAndLatestChecksRouter(LLMRouter):
    """Tests coord steps_completed, latest check tracking overriding earlier fail, and hit_step_limit."""

    def __init__(self, settings: Settings):
        super().__init__(settings=settings)
        self.coord_step = 0
        self.status_snapshots: list[list[dict]] = []

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=40, output_tokens=15, cost_usd=0.0001)

        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            if tools is None:
                yield StreamDelta(text="## What Was Built\n- app.py\n\n## How to Run This Project\n- python app.py", usage=usage)
                return
            self.coord_step += 1
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "u1", "type": "function", "function": {"name": "update_steps", "arguments": {"steps": [{"title": "Build and verify", "status": "in_progress"}]}}},
                        {"id": "rc1", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "py_compile", "target": "app.py"}}},
                        {"id": "s1", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "fixer", "role": "Dev", "brief": "Fix app.py", "workspace": "branch"}}},
                        {"id": "w1", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            if self.coord_step == 2:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "l1", "type": "function", "function": {"name": "swarm_land", "arguments": {"name": "fixer"}}},
                        {"id": "rc2", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "py_compile", "target": "app.py"}}},
                        {"id": "st1", "type": "function", "function": {"name": "swarm_status", "arguments": {}}},
                    ],
                    usage=usage,
                )
                return
            # Step 3 (final budget step): inspect swarm_status and hit step limit with a tool call
            for m in messages:
                if m.get("role") == "tool" and m.get("name") == "swarm_status":
                    self.status_snapshots.append(json.loads(str(m.get("content") or "[]")))
            yield StreamDelta(
                tool_calls=[
                    {"id": "st2", "type": "function", "function": {"name": "swarm_status", "arguments": {}}},
                ],
                usage=usage,
            )
            return

        # Worker fixes broken app.py and posts [done]
        yield StreamDelta(
            tool_calls=[
                {"id": "wf1", "type": "function", "function": {"name": "write_file", "arguments": {"path": "app.py", "content": "def ok():\n    return 1\n"}}},
                {"id": "wf2", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] fixed app.py"}}},
            ],
            usage=usage,
        )


@pytest.mark.asyncio
async def test_coordinator_steps_completed_and_latest_check_overrides_prior_failure(tmp_path: Path):
    (tmp_path / "app.py").write_text("def broken(:\n", encoding="utf-8")
    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "latest_chk.db")
    router = _StepLimitAndLatestChecksRouter(settings)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=SwarmBoard(store),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="turbo",
        max_coordinator_steps=3,
        max_worker_steps=6,
    )
    events = [ev async for ev in coord.run_stream("Fix and check app.py", session_id="s_chk", swarm_id="sw_chk")]
    assert any("event: done" in e for e in events)

    # Coordinator steps_completed was tracked (>= 2 at step 2's swarm_status)
    assert router.status_snapshots
    coord_row = next(r for r in router.status_snapshots[0] if r["name"] == "coordinator")
    assert coord_row["steps"] >= 2

    # Even though py_compile(app.py) failed on step 1, step 2 re-ran it and passed -> step marked 'done', NOT 'failed'!
    sw = store.get_swarm("sw_chk")
    assert sw is not None
    assert sw["steps"] == [{"title": "Build and verify", "status": "done"}]
    store.close()


class _UnlandedDoneOnStepLimitRouter(LLMRouter):
    """Coordinator spawns two branch workers (one [done], one [incomplete]) and hits step limit."""

    def __init__(self, settings: Settings, *, create_conflict_at_step2: Path | None = None):
        super().__init__(settings=settings)
        self.create_conflict_at_step2 = create_conflict_at_step2
        self.coord_step = 0
        self.worker_steps: dict[str, int] = {}

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=30, output_tokens=10, cost_usd=0.0001)

        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            if tools is None:
                yield StreamDelta(text="## What Was Built\n- docs\n\n## How to Run This Project\n- see docs", usage=usage)
                return
            self.coord_step += 1
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "a1", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "docs-done", "role": "Docs", "brief": "Write README.md", "workspace": "branch"}}},
                        {"id": "a2", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "aborted-w", "role": "Dev", "brief": "Abort", "workspace": "branch"}}},
                        {"id": "a3", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            if self.create_conflict_at_step2 is not None:
                # Simulate main workspace changing README.md while docs-done ran -> conflict prevents auto-land
                (self.create_conflict_at_step2 / "README.md").write_text("# Main Conflict\n", encoding="utf-8")
            # Step 2 (budget=2): wait once more without landing docs-done -> hit_step_limit=True
            yield StreamDelta(
                tool_calls=[{"id": "a4", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}}],
                usage=usage,
            )
            return

        if "You are 'docs-done'" in sys_msg:
            yield StreamDelta(
                tool_calls=[
                    {"id": "d1", "type": "function", "function": {"name": "create_file", "arguments": {"path": "README.md", "content": "# Docs\n"}}},
                    {"id": "d2", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] created README.md"}}},
                ],
                usage=usage,
            )
            return

        # aborted-w: hits loop abort via repeated identical read_file
        step = self.worker_steps.get("aborted-w", 0) + 1
        self.worker_steps["aborted-w"] = step
        yield StreamDelta(
            tool_calls=[{"id": f"ab_{step}", "type": "function", "function": {"name": "read_file", "arguments": {"path": "missing.py"}}}],
            usage=usage,
        )


@pytest.mark.asyncio
async def test_hit_step_limit_auto_lands_clean_done_worker_and_preserves_conflicting_done_worker(tmp_path: Path):
    # 1) Auto mode, clean non-conflicting [done] worker -> auto-landed instead of deleted
    ws_auto = tmp_path / "auto_ws"
    ws_auto.mkdir()
    settings_auto = Settings(workspace_root=str(ws_auto), active_provider="deepseek", active_model="deepseek-chat")
    store_auto = SQLiteStore(ws_auto / "auto.db")
    coord_auto = SwarmCoordinator(
        workspace_root=ws_auto,
        llm_router=_UnlandedDoneOnStepLimitRouter(settings_auto),
        settings=settings_auto,
        store=store_auto,
        board=SwarmBoard(store_auto),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store_auto),
        approval_mode="auto",
        max_coordinator_steps=2,
        max_worker_steps=6,
    )
    events_auto = [ev async for ev in coord_auto.run_stream("Auto land on step limit", session_id="s_al", swarm_id="sw_al")]
    assert any("event: done" in e for e in events_auto)
    assert (ws_auto / "README.md").read_text(encoding="utf-8") == "# Docs\n"
    members_auto = {m["name"]: m for m in store_auto.get_swarm_members("sw_al")}
    assert members_auto["aborted-w"]["status"] == "killed"
    store_auto.close()

    # 2) Conflicting [done] worker cannot be auto-landed -> marked 'stopped' & workspace preserved!
    ws_conf = tmp_path / "conf_ws"
    ws_conf.mkdir()
    settings_conf = Settings(workspace_root=str(ws_conf), active_provider="deepseek", active_model="deepseek-chat")
    store_conf = SQLiteStore(ws_conf / "conf.db")
    coord_conf = SwarmCoordinator(
        workspace_root=ws_conf,
        llm_router=_UnlandedDoneOnStepLimitRouter(settings_conf, create_conflict_at_step2=ws_conf),
        settings=settings_conf,
        store=store_conf,
        board=SwarmBoard(store_conf),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store_conf),
        approval_mode="auto",
        max_coordinator_steps=2,
        max_worker_steps=6,
    )
    events_conf = [ev async for ev in coord_conf.run_stream("Preserve conflicting done", session_id="s_cf", swarm_id="sw_cf")]
    assert any("event: done" in e for e in events_conf)
    assert (ws_conf / "README.md").read_text(encoding="utf-8") == "# Main Conflict\n"
    members_conf = {m["name"]: m for m in store_conf.get_swarm_members("sw_cf")}
    assert members_conf["docs-done"]["status"] == "stopped"
    assert members_conf["aborted-w"]["status"] == "killed"
    preserved_ws = Path(members_conf["docs-done"]["workspace_path"])
    assert (preserved_ws / "README.md").read_text(encoding="utf-8") == "# Docs\n"
    report_ev = [e for e in events_conf if e.startswith("event: report\n")][-1]
    report_data = json.loads(report_ev.split("data: ", 1)[1])
    assert "docs-done" in report_data["remaining_issues"]
    assert "README.md" in report_data["remaining_issues"]
    store_conf.close()


class _LandGuardAndCacheRouter(LLMRouter):
    """Tests swarm_land blocking stale [incomplete] overwrite over [done] + read_cache invalidation."""

    def __init__(self, settings: Settings):
        super().__init__(settings=settings)
        self.coord_step = 0
        self.land_blocked_obs = ""
        self.land_forced_obs = ""
        self.coord_reread_obs = ""
        self.verifier_reread_obs = ""
        self.worker_steps: dict[str, int] = {}

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=30, output_tokens=10, cost_usd=0.0001)

        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            self.coord_step += 1
            if self.coord_step == 1:
                # Coordinator reads shared.py first (populates shared_read_cache), then spawns worker-good & worker-stale
                yield StreamDelta(
                    tool_calls=[
                        {"id": "cr1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "shared.py"}}},
                        {"id": "ca1", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "worker-good", "role": "Dev", "brief": "Update shared.py", "workspace": "branch"}}},
                        {"id": "ca2", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "worker-stale", "role": "Dev", "brief": "Stale edit shared.py", "workspace": "branch"}}},
                        {"id": "cw1", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            if self.coord_step == 2:
                yield StreamDelta(
                    tool_calls=[{"id": "cw2", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}}],
                    usage=usage,
                )
                return
            if self.coord_step == 3:
                # Land worker-good first, then spawn inherit verifier (reads shared.py)
                yield StreamDelta(
                    tool_calls=[
                        {"id": "cl1", "type": "function", "function": {"name": "swarm_land", "arguments": {"name": "worker-good"}}},
                        # Attempt to land incomplete worker-stale over worker-good -> MUST be refused!
                        {"id": "cl2", "type": "function", "function": {"name": "swarm_land", "arguments": {"name": "worker-stale"}}},
                        # Coordinator re-reads shared.py -> cache must have been invalidated!
                        {"id": "cr2", "type": "function", "function": {"name": "read_file", "arguments": {"path": "shared.py"}}},
                    ],
                    usage=usage,
                )
                return
            if self.coord_step == 4:
                for m in messages:
                    if m.get("role") == "tool" and m.get("name") == "swarm_land":
                        self.land_blocked_obs = str(m.get("content") or "")
                    if m.get("role") == "tool" and m.get("name") == "read_file":
                        self.coord_reread_obs = str(m.get("content") or "")
                # Also test force=true bypasses the guard, and spawn inherit verifier that reads shared.py
                yield StreamDelta(
                    tool_calls=[
                        {"id": "cl3", "type": "function", "function": {"name": "swarm_land", "arguments": {"name": "worker-stale", "force": True}}},
                        {"id": "cv1", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "verifier", "role": "Verifier", "brief": "Read shared.py", "workspace": "inherit"}}},
                        {"id": "cw3", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            if self.coord_step == 5:
                for m in messages:
                    if m.get("role") == "tool" and m.get("name") == "swarm_land":
                        self.land_forced_obs = str(m.get("content") or "")
                yield StreamDelta(
                    tool_calls=[
                        {"id": "ck1", "type": "function", "function": {"name": "swarm_kill", "arguments": {"name": "worker-good"}}},
                        {"id": "ck2", "type": "function", "function": {"name": "swarm_kill", "arguments": {"name": "worker-stale"}}},
                        {"id": "ck3", "type": "function", "function": {"name": "swarm_kill", "arguments": {"name": "verifier"}}},
                    ],
                    usage=usage,
                )
                return
            yield StreamDelta(text="Verified land guard and cache invalidation.", usage=usage)
            return

        if "You are 'worker-good'" in sys_msg:
            yield StreamDelta(
                tool_calls=[
                    {"id": "wg1", "type": "function", "function": {"name": "write_file", "arguments": {"path": "shared.py", "content": "VALUE = 'good'\n"}}},
                    {"id": "wg2", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] updated shared.py"}}},
                ],
                usage=usage,
            )
            return

        if "You are 'worker-stale'" in sys_msg:
            step = self.worker_steps.get("worker-stale", 0) + 1
            self.worker_steps["worker-stale"] = step
            if step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "ws1", "type": "function", "function": {"name": "write_file", "arguments": {"path": "shared.py", "content": "VALUE = 'stale'\n"}}},
                    ],
                    usage=usage,
                )
                return
            # Trigger loop abort -> [incomplete]
            yield StreamDelta(
                tool_calls=[{"id": f"ws_ab_{step}", "type": "function", "function": {"name": "edit_file", "arguments": {"path": "missing.py", "target": "x", "replacement": "y"}}}],
                usage=usage,
            )
            return

        if "You are 'verifier'" in sys_msg:
            step = self.worker_steps.get("verifier", 0) + 1
            self.worker_steps["verifier"] = step
            if step == 1:
                yield StreamDelta(
                    tool_calls=[{"id": "vr1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "shared.py"}}}],
                    usage=usage,
                )
                return
            self.verifier_reread_obs = str(messages[-1].get("content") or "")
            yield StreamDelta(
                tool_calls=[{"id": "vr2", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] verified"}}}],
                usage=usage,
            )


@pytest.mark.asyncio
async def test_swarm_land_guard_blocks_incomplete_over_done_and_invalidates_cache(tmp_path: Path):
    (tmp_path / "shared.py").write_text("VALUE = 'initial'\n", encoding="utf-8")
    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "land_guard.db")
    router = _LandGuardAndCacheRouter(settings)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=SwarmBoard(store),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="turbo",
        max_coordinator_steps=8,
        max_worker_steps=8,
    )
    # Attach optional _coord_read_cache to verify explicit invalidation path as well
    coord._coord_read_cache = {"dummy|read_file|shared.py|None|None": "VALUE = 'initial'\n"}  # type: ignore[attr-defined]

    events = [ev async for ev in coord.run_stream("Land guard and cache", session_id="s_lg", swarm_id="sw_lg")]
    assert any("event: done" in e for e in events)

    # 1. Incomplete worker-stale was blocked from overwriting worker-good's landed shared.py
    blocked_data = json.loads(router.land_blocked_obs)
    assert blocked_data["blocked_by_guard"] is True
    assert "shared.py" in blocked_data["overlapping_files"]
    assert blocked_data["landed_by"]["shared.py"] == "worker-good"
    assert (tmp_path / "shared.py").read_text(encoding="utf-8") == "VALUE = 'good'\n"

    # 2. force=True bypassed the guard (even though turbo mode still skips conflicting file)
    assert "blocked_by_guard" not in router.land_forced_obs

    # 3. Coordinator and inherit verifier read the newly landed content, not stale cached initial content
    assert "VALUE = 'good'" in router.coord_reread_obs
    assert "[cached]" not in router.coord_reread_obs
    assert "VALUE = 'good'" in router.verifier_reread_obs
    assert "dummy|read_file|shared.py|None|None" not in coord._coord_read_cache  # type: ignore[attr-defined]
    store.close()
