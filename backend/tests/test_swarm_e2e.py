"""End-to-end /swarm multi-agent integration test: coordinator -> parallel workers -> land -> verifier -> report."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.config.settings import Settings, get_settings
from app.database.sqlite_store import SQLiteStore, get_sqlite_store
from app.llm.base import StreamDelta, TokenUsage
from app.llm.router import LLMRouter
from app.main import app
from app.memory.session_manager import SessionManager, get_session_manager
from app.security.approval_manager import ApprovalManager, get_approval_manager
from app.swarm import SwarmBoard, SwarmCoordinator


class _ScriptedSwarmRouter(LLMRouter):
    """Deterministic multi-agent router driving coordinator, two parallel workers, and a verifier."""

    def __init__(self, settings: Settings):
        super().__init__(settings=settings)
        self.coord_step = 0
        self.worker_steps: dict[str, int] = {}
        self.active_workers: set[str] = set()
        self.max_overlap = 0

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=120, output_tokens=40, cost_usd=0.0002)

        # --- COORDINATOR ---
        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            self.coord_step += 1
            if self.coord_step == 1:
                yield StreamDelta(
                    thinking="Breaking work into parallel module + test slices.",
                    tool_calls=[
                        {"id": "c1", "type": "function", "function": {"name": "swarm_title", "arguments": {"title": "Parallel Math Module"}}},
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {
                                "name": "update_steps",
                                "arguments": {
                                    "steps": [
                                        {"title": "Spawn parallel workers", "status": "in_progress"},
                                        {"title": "Land worker edits", "status": "pending"},
                                        {"title": "Verify with pytest", "status": "pending"},
                                    ]
                                },
                            },
                        },
                        {
                            "id": "c3",
                            "type": "function",
                            "function": {
                                "name": "swarm_add",
                                "arguments": {
                                    "name": "worker-impl",
                                    "role": "Implementer",
                                    "brief": "Create math_utils.py with add(a, b) and mul(a, b).",
                                    "workspace": "branch",
                                },
                            },
                        },
                        {
                            "id": "c4",
                            "type": "function",
                            "function": {
                                "name": "swarm_add",
                                "arguments": {
                                    "name": "worker-tests",
                                    "role": "Test Author",
                                    "brief": "Create test_math_utils.py testing add and mul.",
                                    "workspace": "branch",
                                },
                            },
                        },
                    ],
                    usage=usage,
                )
                return

            if self.coord_step == 2:
                # Wait for first worker [done], then check status / wait again if needed
                yield StreamDelta(
                    tool_calls=[{"id": "c5", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}}],
                    usage=usage,
                )
                return

            if self.coord_step == 3:
                # Ensure both workers finished (poll board once or wait if only 1 done so far)
                yield StreamDelta(
                    tool_calls=[
                        {"id": "c6", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 5}}},
                        {"id": "c7", "type": "function", "function": {"name": "swarm_status", "arguments": {}}},
                    ],
                    usage=usage,
                )
                return

            if self.coord_step == 4:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "c8", "type": "function", "function": {"name": "swarm_land", "arguments": {"name": "worker-impl"}}},
                        {"id": "c9", "type": "function", "function": {"name": "swarm_land", "arguments": {"name": "worker-tests"}}},
                        {
                            "id": "c10",
                            "type": "function",
                            "function": {
                                "name": "update_steps",
                                "arguments": {
                                    "steps": [
                                        {"title": "Spawn parallel workers", "status": "done"},
                                        {"title": "Land worker edits", "status": "done"},
                                        {"title": "Verify with pytest", "status": "in_progress"},
                                    ]
                                },
                            },
                        },
                    ],
                    usage=usage,
                )
                return

            if self.coord_step == 5:
                yield StreamDelta(
                    tool_calls=[
                        {
                            "id": "c11",
                            "type": "function",
                            "function": {
                                "name": "swarm_add",
                                "arguments": {
                                    "name": "verifier",
                                    "role": "Verifier",
                                    "brief": "Run pytest on test_math_utils.py and report results.",
                                    "workspace": "inherit",
                                },
                            },
                        },
                        {"id": "c12", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return

            if self.coord_step == 6:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "c13", "type": "function", "function": {"name": "swarm_kill", "arguments": {"name": "worker-impl"}}},
                        {"id": "c14", "type": "function", "function": {"name": "swarm_kill", "arguments": {"name": "worker-tests"}}},
                        {"id": "c15", "type": "function", "function": {"name": "swarm_kill", "arguments": {"name": "verifier"}}},
                        {
                            "id": "c16",
                            "type": "function",
                            "function": {
                                "name": "update_steps",
                                "arguments": {
                                    "steps": [
                                        {"title": "Spawn parallel workers", "status": "done"},
                                        {"title": "Land worker edits", "status": "done"},
                                        {"title": "Verify with pytest", "status": "done"},
                                    ]
                                },
                            },
                        },
                    ],
                    usage=usage,
                )
                return

            yield StreamDelta(
                text="Swarm complete: math_utils.py and test_math_utils.py were built in parallel, landed, and verified with pytest.",
                usage=usage,
            )
            return

        # --- WORKERS & VERIFIER ---
        if "You are 'worker-impl'" in sys_msg:
            step = self.worker_steps.get("worker-impl", 0) + 1
            self.worker_steps["worker-impl"] = step
            if step == 1:
                self.active_workers.add("worker-impl")
                self.max_overlap = max(self.max_overlap, len(self.active_workers))
                await asyncio.sleep(0.05)  # Encourage concurrent overlap with worker-tests
                yield StreamDelta(
                    tool_calls=[{
                        "id": "w1",
                        "type": "function",
                        "function": {
                            "name": "create_file",
                            "arguments": {
                                "path": "math_utils.py",
                                "content": "def add(a: int, b: int) -> int:\n    return a + b\n\ndef mul(a: int, b: int) -> int:\n    return a * b\n",
                            },
                        },
                    }],
                    usage=usage,
                )
                return
            self.active_workers.discard("worker-impl")
            yield StreamDelta(
                tool_calls=[{"id": "w2", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] Created math_utils.py"}}}],
                usage=usage,
            )
            return

        if "You are 'worker-tests'" in sys_msg:
            step = self.worker_steps.get("worker-tests", 0) + 1
            self.worker_steps["worker-tests"] = step
            if step == 1:
                self.active_workers.add("worker-tests")
                self.max_overlap = max(self.max_overlap, len(self.active_workers))
                await asyncio.sleep(0.05)
                yield StreamDelta(
                    tool_calls=[{
                        "id": "t1",
                        "type": "function",
                        "function": {
                            "name": "create_file",
                            "arguments": {
                                "path": "test_math_utils.py",
                                "content": "from math_utils import add, mul\n\ndef test_ops():\n    assert add(2, 3) == 5\n    assert mul(3, 4) == 12\n",
                            },
                        },
                    }],
                    usage=usage,
                )
                return
            self.active_workers.discard("worker-tests")
            yield StreamDelta(
                tool_calls=[{"id": "t2", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] Created test_math_utils.py"}}}],
                usage=usage,
            )
            return

        if "You are 'verifier'" in sys_msg:
            step = self.worker_steps.get("verifier", 0) + 1
            self.worker_steps["verifier"] = step
            if step == 1:
                yield StreamDelta(
                    tool_calls=[{"id": "v1", "type": "function", "function": {"name": "run_tests", "arguments": {"test_path": "test_math_utils.py"}}}],
                    usage=usage,
                )
                return
            last_tool = messages[-1]["content"]
            yield StreamDelta(
                tool_calls=[{"id": "v2", "type": "function", "function": {"name": "post_message", "arguments": {"content": f"@coordinator [done] Verifier pytest result: {last_tool}"}}}],
                usage=usage,
            )
            return


@pytest.mark.asyncio
async def test_e2e_swarm_coordinator_parallel_workers_verifier(tmp_path: Path):
    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "e2e.db")
    board = SwarmBoard(store)
    approval_mgr = ApprovalManager()
    session_mgr = SessionManager(store=store)
    router = _ScriptedSwarmRouter(settings)

    coordinator = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=board,
        approval_manager=approval_mgr,
        session_manager=session_mgr,
        auto_approve=True,
    )

    events: list[tuple[str, dict]] = []
    async for chunk in coordinator.run_stream("Build math_utils and unit tests", session_id="e2e-sess", swarm_id="sw_e2e"):
        lines = chunk.strip().split("\n")
        ev_type = lines[0].replace("event: ", "")
        ev_data = json.loads(lines[1].replace("data: ", ""))
        events.append((ev_type, ev_data))

    ev_names = [e[0] for e in events]
    assert "swarm_init" in ev_names
    assert "swarm_title" in ev_names
    assert "steps" in ev_names
    assert "swarm_member" in ev_names
    assert "swarm_board" in ev_names
    assert "swarm_land" in ev_names
    assert "swarm_status" in ev_names
    assert "report" in ev_names
    assert "done" in ev_names
    assert any(t == "swarm_status" and d.get("status") == "completed" for t, d in events)
    assert any(t == "swarm_member" and d.get("name") == "coordinator" and d.get("status") == "waiting" for t, d in events)

    # Verify concurrent execution of parallel workers
    assert router.max_overlap >= 2

    # Verify landed files exist in main workspace and pass pytest
    assert (tmp_path / "math_utils.py").exists()
    assert (tmp_path / "test_math_utils.py").exists()

    # Verify SQLite persistence of swarm, board, members, and logs
    swarm_rec = store.get_swarm("sw_e2e")
    assert swarm_rec is not None
    assert swarm_rec["title"] == "Parallel Math Module"
    assert swarm_rec["status"] == "completed"

    members = {m["name"]: m for m in store.get_swarm_members("sw_e2e")}
    assert members["worker-impl"]["status"] == "killed"
    assert members["worker-tests"]["status"] == "killed"
    assert members["verifier"]["status"] == "killed"

    board_msgs = store.read_swarm_board("sw_e2e")
    assert any(m["sender"] == "verifier" and m["is_done"] and "passed" in m["content"].lower() for m in board_msgs)

    logs_impl = store.get_swarm_logs("sw_e2e", member_name="worker-impl")
    assert any(entry["event_type"] == "tool_call" and entry["payload"]["tool"] == "create_file" for entry in logs_impl)

    store.close()


@pytest.mark.asyncio
async def test_swarm_api_endpoints_and_slash_command(tmp_path: Path):
    store = SQLiteStore(tmp_path / "api_swarm.db")
    board = SwarmBoard(store)
    store.create_swarm("sw_api", "sess_api", "API Swarm", "Test board API", str(tmp_path), "deepseek:deepseek-chat")
    await board.post_message("sw_api", "coordinator", "@worker-1 start")
    store.upsert_swarm_member(
        "sw_api",
        "worker-1",
        role="Engineer",
        model="deepseek-chat",
        provider="deepseek",
        status="waiting",
        workspace_mode="branch",
        workspace_path=str(tmp_path),
    )
    store.append_swarm_log("sw_api", "worker-1", "tool_call", {"tool": "read_file", "arguments": {"path": "app.py"}})

    settings = Settings(workspace_root=str(tmp_path))
    mgr = SessionManager(store=store)

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_sqlite_store] = lambda: store
    app.dependency_overrides[get_session_manager] = lambda: mgr
    app.dependency_overrides[get_approval_manager] = lambda: ApprovalManager()

    # Override get_swarm_board by patching module dependency
    from app.swarm import get_swarm_board

    app.dependency_overrides[get_swarm_board] = lambda: board

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            list_res = await client.get("/api/swarm")
            assert list_res.status_code == 200
            assert list_res.json()["total_count"] == 1

            detail_res = await client.get("/api/swarm/sw_api")
            assert detail_res.status_code == 200
            detail = detail_res.json()
            assert detail["swarm"]["title"] == "API Swarm"
            assert len(detail["members"]) == 1
            assert len(detail["board"]) == 1

            post_res = await client.post("/api/swarm/sw_api/board", json={"sender": "user", "content": "@worker-1 check status"})
            assert post_res.status_code == 200
            assert post_res.json()["message"]["seq"] == 2

            logs_res = await client.get("/api/swarm/sw_api/logs?member=worker-1")
            assert logs_res.status_code == 200
            assert logs_res.json()["logs"][0]["payload"]["tool"] == "read_file"

            # Verify /new slash command on /api/assistant
            new_res = await client.post("/api/assistant", json={"session_id": "sess_api", "message": "/new"})
            assert new_res.status_code == 200
            assert '"command": "/new"' in new_res.text
    finally:
        app.dependency_overrides.clear()
        store.close()


class _RevivableMentionRouter(LLMRouter):
    """Scripted router verifying @mention revival of a waiting worker."""

    def __init__(self, settings: Settings):
        super().__init__(settings=settings)
        self.coord_step = 0
        self.worker_step = 0
        self.worker_msg_counts: list[int] = []

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=60, output_tokens=20, cost_usd=0.0001)

        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            self.coord_step += 1
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {
                            "id": "r1",
                            "type": "function",
                            "function": {
                                "name": "swarm_add",
                                "arguments": {"name": "worker-a", "role": "Author", "brief": "Create v1.txt", "workspace": "share"},
                            },
                        },
                        {"id": "r2", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            if self.coord_step == 2:
                # Worker is now waiting; revive it via @worker-a board mention!
                yield StreamDelta(
                    tool_calls=[
                        {"id": "r3", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@worker-a please also create v2.txt"}}},
                        {"id": "r4", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            if self.coord_step == 3:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "r5", "type": "function", "function": {"name": "swarm_land", "arguments": {"name": "worker-a"}}},
                        {"id": "r6", "type": "function", "function": {"name": "swarm_kill", "arguments": {"name": "worker-a"}}},
                    ],
                    usage=usage,
                )
                return
            yield StreamDelta(text="Revived worker completed v1.txt and v2.txt.", usage=usage)
            return

        # Worker turns (turn 1 -> create v1 & [done]; turn 3 after revival -> create v2 & [done])
        self.worker_step += 1
        self.worker_msg_counts.append(len(messages))
        if self.worker_step == 1:
            yield StreamDelta(
                tool_calls=[{"id": "w1", "type": "function", "function": {"name": "create_file", "arguments": {"path": "v1.txt", "content": "one"}}}],
                usage=usage,
            )
            return
        if self.worker_step == 2:
            yield StreamDelta(
                tool_calls=[{"id": "w2", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] created v1.txt"}}}],
                usage=usage,
            )
            return
        if self.worker_step == 3:
            yield StreamDelta(
                tool_calls=[{"id": "w3", "type": "function", "function": {"name": "create_file", "arguments": {"path": "v2.txt", "content": "two"}}}],
                usage=usage,
            )
            return
        yield StreamDelta(
            tool_calls=[{"id": "w4", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] created v2.txt"}}}],
            usage=usage,
        )


@pytest.mark.asyncio
async def test_swarm_revivable_mention_worker(tmp_path: Path):
    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "revive.db")
    board = SwarmBoard(store)
    router = _RevivableMentionRouter(settings)
    mgr = ApprovalManager()
    session_mgr = SessionManager(store=store)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=board,
        approval_manager=mgr,
        session_manager=session_mgr,
        auto_approve=True,
    )

    events = [ev async for ev in coord.run_stream("Test revivable worker", session_id="s_rev", swarm_id="sw_rev")]
    assert any("event: done" in e for e in events)
    assert (tmp_path / "v1.txt").read_text(encoding="utf-8") == "one"
    assert (tmp_path / "v2.txt").read_text(encoding="utf-8") == "two"
    # Message history preserved across revival (step 3 had previous messages + new wakeup prompt)
    assert router.worker_msg_counts[2] > router.worker_msg_counts[1]
    store.close()


class _GraceAndBudgetRouter(LLMRouter):
    """Worker needs > max_worker_steps and coordinator hits step limit while worker still runs."""

    def __init__(self, settings: Settings):
        super().__init__(settings=settings)
        self.coord_step = 0
        self.worker_step = 0

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=40, output_tokens=15, cost_usd=0.0001)

        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            self.coord_step += 1
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {
                            "id": "g1",
                            "type": "function",
                            "function": {
                                "name": "swarm_add",
                                "arguments": {"name": "slow-worker", "role": "Builder", "brief": "Write out.txt after delay", "workspace": "inherit"},
                            },
                        }
                    ],
                    usage=usage,
                )
                return
            # Coordinator uses all remaining steps reading board so max_coordinator_steps is hit BEFORE slow-worker finishes
            yield StreamDelta(
                tool_calls=[{"id": f"g_{self.coord_step}", "type": "function", "function": {"name": "read_board", "arguments": {"since_seq": 0}}}],
                usage=usage,
            )
            return

        # Worker takes 5 steps (exceeds max_worker_steps=4 -> must get +12 grace extension instead of [INCOMPLETE]!)
        self.worker_step += 1
        if self.worker_step < 5:
            if self.worker_step == 1:
                await asyncio.sleep(0.15)
            yield StreamDelta(
                tool_calls=[{"id": f"w_{self.worker_step}", "type": "function", "function": {"name": "read_file", "arguments": {"path": f"input{self.worker_step}.txt"}}}],
                usage=usage,
            )
            return
        if self.worker_step == 5:
            yield StreamDelta(
                tool_calls=[{"id": "w_write", "type": "function", "function": {"name": "create_file", "arguments": {"path": "grace_ok.txt", "content": "finished"}}}],
                usage=usage,
            )
            return
        yield StreamDelta(
            tool_calls=[{"id": "w_done", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] Completed after extension"}}}],
            usage=usage,
        )


@pytest.mark.asyncio
async def test_swarm_grace_wait_and_worker_extension(tmp_path: Path):
    for i in range(1, 5):
        (tmp_path / f"input{i}.txt").write_text(str(i), encoding="utf-8")
    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "grace.db")
    board = SwarmBoard(store)
    router = _GraceAndBudgetRouter(settings)
    mgr = ApprovalManager()
    session_mgr = SessionManager(store=store)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=board,
        approval_manager=mgr,
        session_manager=session_mgr,
        approval_mode="turbo",
        max_coordinator_steps=4,
        max_worker_steps=4,
    )

    events = [ev async for ev in coord.run_stream("Grace budget test", session_id="s_grace", swarm_id="sw_grace")]
    assert any("event: done" in e for e in events)
    assert any("budget_extension" in e for e in events)
    assert (tmp_path / "grace_ok.txt").read_text(encoding="utf-8") == "finished"
    msgs = store.read_swarm_board("sw_grace")
    assert any(m["sender"] == "slow-worker" and m["is_done"] and "[INCOMPLETE" not in m["content"] for m in msgs)
    store.close()


class _HitLimitSynthesisRouter(LLMRouter):
    """Simulates coordinator hitting max_coordinator_steps mid-narration alongside a tool call."""

    def __init__(self, settings: Settings):
        super().__init__(settings=settings)
        self.coord_step = 0

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=50, output_tokens=20, cost_usd=0.0001)

        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            if tools is None:
                yield StreamDelta(
                    text=(
                        "## What Was Built\n- `hello.py`: sample module.\n\n"
                        "## How to Run This Project\n- Run `pytest`."
                    ),
                    usage=usage,
                )
                return
            self.coord_step += 1
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {
                            "id": "s1",
                            "type": "function",
                            "function": {
                                "name": "update_steps",
                                "arguments": {"steps": [{"title": "Verify workspace", "status": "in_progress"}]},
                            },
                        },
                        {
                            "id": "s2",
                            "type": "function",
                            "function": {
                                "name": "swarm_add",
                                "arguments": {"name": "dev", "role": "Dev", "brief": "Create hello.py", "workspace": "inherit"},
                            },
                        },
                    ],
                    usage=usage,
                )
                return
            # On final budget step, emit incomplete mid-step prose alongside tool_call
            yield StreamDelta(
                text="Let me check the workspace status now.",
                tool_calls=[{"id": "s3", "type": "function", "function": {"name": "read_board", "arguments": {"since_seq": 0}}}],
                usage=usage,
            )
            return

        yield StreamDelta(
            tool_calls=[{"id": "wd1", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] checked"}}}],
            usage=usage,
        )


@pytest.mark.asyncio
async def test_swarm_step_limit_auto_finalizes_and_synthesizes(tmp_path: Path):
    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "synth.db")
    board = SwarmBoard(store)
    router = _HitLimitSynthesisRouter(settings)
    mgr = ApprovalManager()
    session_mgr = SessionManager(store=store)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=board,
        approval_manager=mgr,
        session_manager=session_mgr,
        approval_mode="auto",
        max_coordinator_steps=2,
        max_worker_steps=4,
    )

    events = [ev async for ev in coord.run_stream("Build hello", session_id="s_syn", swarm_id="sw_syn")]
    report_ev = [ev for ev in events if ev.startswith("event: report\n")][-1]
    report_data = json.loads(report_ev.split("data: ", 1)[1])
    assert "## What Was Built" in report_data["summary"]
    assert "## How to Run This Project" in report_data["summary"]

    sw = store.get_swarm("sw_syn")
    assert sw is not None
    assert sw["steps"] and all(s["status"] == "done" for s in sw["steps"])
    members = {m["name"]: m for m in store.get_swarm_members("sw_syn")}
    assert members["dev"]["status"] == "killed"
    store.close()


class _GhostAndLoopGuardRouter(LLMRouter):
    """Tests coordinator _json_parse_error guard + worker loop detection/early abort + [incomplete] separation."""

    def __init__(self, settings: Settings):
        super().__init__(settings=settings)
        self.coord_step = 0
        self.coord_histories: list[list[dict]] = []
        self.worker_histories: list[list[dict]] = []
        self.worker_calls = 0

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=40, output_tokens=15, cost_usd=0.0001)

        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            self.coord_step += 1
            self.coord_histories.append([dict(m) for m in messages])
            if self.coord_step == 1:
                # Emit truncated swarm_add with _json_parse_error -> MUST NOT spawn ghost 'worker'
                yield StreamDelta(
                    tool_calls=[
                        {
                            "id": "bad_add",
                            "type": "function",
                            "function": {
                                "name": "swarm_add",
                                "arguments": {"_json_parse_error": "Tool call 'swarm_add' arguments were truncated."},
                            },
                        }
                    ],
                    finish_reason="length",
                    usage=usage,
                )
                return
            if self.coord_step == 2:
                yield StreamDelta(
                    tool_calls=[
                        {
                            "id": "good_add",
                            "type": "function",
                            "function": {
                                "name": "swarm_add",
                                "arguments": {"name": "looper", "role": "Engineer", "brief": "Update target.py", "workspace": "inherit"},
                            },
                        },
                        {"id": "wait_1", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            if self.coord_step == 3:
                yield StreamDelta(
                    tool_calls=[{"id": "kill_1", "type": "function", "function": {"name": "swarm_kill", "arguments": {"name": "looper"}}}],
                    usage=usage,
                )
                return
            yield StreamDelta(text="Handled parse error and aborted stuck worker cleanly.", usage=usage)
            return

        # Worker 'looper': turn 1 truncated JSON create_file, turns 2..6 identical failing edit_file
        self.worker_calls += 1
        self.worker_histories.append([dict(m) for m in messages])
        if self.worker_calls == 1:
            yield StreamDelta(
                tool_calls=[
                    {
                        "id": "w_trunc",
                        "type": "function",
                        "function": {
                            "name": "create_file",
                            "arguments": {"_json_parse_error": "Tool call 'create_file' (target='target.py') arguments were truncated."},
                        },
                    }
                ],
                finish_reason="length",
                usage=usage,
            )
            return

        # Repeat identical failing edit_file -> loop detection must block and abort well before 20 steps
        yield StreamDelta(
            tool_calls=[
                {
                    "id": f"w_loop_{self.worker_calls}",
                    "type": "function",
                    "function": {
                        "name": "edit_file",
                        "arguments": {"path": "missing.py", "target": "x = 1", "replacement": "x = 2"},
                    },
                }
            ],
            usage=usage,
        )


@pytest.mark.asyncio
async def test_swarm_guards_ghost_workers_history_and_worker_retry_loops(tmp_path: Path):
    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "guards.db")
    board = SwarmBoard(store)
    router = _GhostAndLoopGuardRouter(settings)
    mgr = ApprovalManager()
    session_mgr = SessionManager(store=store)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=board,
        approval_manager=mgr,
        session_manager=session_mgr,
        approval_mode="turbo",
        max_coordinator_steps=8,
        max_worker_steps=20,
    )

    events = [ev async for ev in coord.run_stream("Test guards", session_id="s_guard", swarm_id="sw_guard")]
    assert any("event: done" in e for e in events)

    # 1. No ghost 'worker' member was spawned from _json_parse_error
    members = {m["name"]: m for m in store.get_swarm_members("sw_guard")}
    assert "worker" not in members
    assert set(members.keys()) == {"coordinator", "looper"}

    # 2. Neither coordinator nor worker history fed _json_parse_error back into tool_calls
    for msg in router.coord_histories[1]:
        assert "_json_parse_error" not in json.dumps(msg.get("tool_calls") or [])
    for msg in router.worker_histories[1]:
        assert "_json_parse_error" not in json.dumps(msg.get("tool_calls") or [])
    assert any("finish_reason='length'" in str(m.get("content") or "") for m in router.coord_histories[1] if m.get("role") == "user")

    # 3. Worker aborted early (<< 20 steps) and posted [incomplete] with is_done=False
    assert router.worker_calls <= 6
    logs_looper = store.get_swarm_logs("sw_guard", member_name="looper")
    assert any(entry["event_type"] == "loop_abort" for entry in logs_looper)
    board_msgs = store.read_swarm_board("sw_guard")
    inc_msgs = [m for m in board_msgs if m["sender"] == "looper" and "[incomplete]" in m["content"]]
    assert len(inc_msgs) == 1
    assert inc_msgs[0]["is_done"] is False
    store.close()


def test_auto_step_estimation_and_worker_message_compaction():
    from app.orchestrator.tool_helpers import compact_worker_messages, estimate_worker_steps

    verifier_steps = estimate_worker_steps(
        "Run pytest on tests/ and report results.",
        role="Verifier",
        workspace_mode="inherit",
        base_steps=36,
    )
    assert verifier_steps <= 24

    heavy_fe_brief = (
        "Create:\n"
        "1. frontend/src/main.tsx\n"
        "2. frontend/src/App.tsx\n"
        "3. frontend/src/lib/api.ts\n"
        "4. frontend/src/lib/endpoints.ts\n"
        "5. frontend/src/components/UploadPanel.tsx\n"
        "6. frontend/src/components/KpiCards.tsx\n"
        "7. frontend/src/components/Dashboard.tsx\n"
    )
    fe_steps = estimate_worker_steps(heavy_fe_brief, role="Frontend Core Engineer", workspace_mode="branch", base_steps=36)
    assert fe_steps >= 60

    # Build a 32-message history with assistant(tool_calls) + tool pairs and a board wakeup
    msgs: list[dict] = [
        {"role": "system", "content": "You are worker"},
        {"role": "user", "content": "Initial brief"},
    ]
    for i in range(15):
        if i == 3:
            msgs.append({"role": "user", "content": "BOARD MESSAGE #2 from @coordinator: finish App.tsx"})
            msgs.append({"role": "assistant", "content": "Ok", "tool_calls": [{"id": f"tc_{i}", "type": "function", "function": {"name": "create_file", "arguments": {"path": f"f{i}.tsx", "content": "x"}}}]})
        else:
            msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"tc_{i}", "type": "function", "function": {"name": "append_file", "arguments": {"path": f"f{i}.tsx", "content": "y"}}}]})
        msgs.append({"role": "tool", "tool_call_id": f"tc_{i}", "name": "append_file", "content": "ok"})

    compacted = compact_worker_messages(msgs, max_messages=24, keep_tail=10)
    assert len(compacted) < len(msgs)
    assert compacted[0]["role"] == "system"
    assert compacted[1]["role"] == "user"
    # No orphaned tool messages: every tool message must follow an assistant(tool_calls) or tool message
    for idx, m in enumerate(compacted):
        if m.get("role") == "tool":
            prev = compacted[idx - 1]
            assert prev.get("role") == "tool" or (prev.get("role") == "assistant" and prev.get("tool_calls"))
    joined = "\n".join(str(m.get("content") or "") for m in compacted)
    assert "COMPACTED WORKER PROGRESS CHECKPOINT" in joined
    assert "BOARD MESSAGE #2" in joined


class _AutoLimitsAndWaitRouter(LLMRouter):
    """Tests auto-sized swarm_add budgets, swarm_limits, and instant swarm_wait when idle."""

    def __init__(self, settings: Settings):
        super().__init__(settings=settings)
        self.coord_step = 0
        self.observed_max_tokens: list[int | None] = []
        self.wait_when_idle_obs = ""

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, max_tokens=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=30, output_tokens=10, cost_usd=0.0001)

        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            self.coord_step += 1
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {
                            "id": "al_1",
                            "type": "function",
                            "function": {
                                "name": "swarm_add",
                                "arguments": {
                                    "name": "fe-core",
                                    "role": "Frontend Core",
                                    "brief": "Create 1. a.tsx 2. b.tsx 3. c.tsx 4. d.tsx 5. e.tsx 6. f.tsx 7. g.tsx",
                                    "workspace": "inherit",
                                },
                            },
                        },
                        {
                            "id": "al_2",
                            "type": "function",
                            "function": {
                                "name": "swarm_limits",
                                "arguments": {
                                    "name": "fe-core",
                                    "max_steps": 58,
                                    "max_coordinator_steps": 10,
                                    "output_tokens": 6144,
                                },
                            },
                        },
                        {"id": "al_3", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            if self.coord_step == 2:
                # Worker is now waiting/idle; calling swarm_wait(timeout=300) must return immediately without sleeping!
                yield StreamDelta(
                    tool_calls=[
                        {"id": "al_4", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 300}}},
                        {"id": "al_5", "type": "function", "function": {"name": "swarm_status", "arguments": {}}},
                    ],
                    usage=usage,
                )
                return
            if self.coord_step == 3:
                for m in messages:
                    if m.get("role") == "tool" and m.get("name") == "swarm_wait":
                        self.wait_when_idle_obs = str(m.get("content") or "")
                yield StreamDelta(
                    tool_calls=[{"id": "al_6", "type": "function", "function": {"name": "swarm_kill", "arguments": {"name": "fe-core"}}}],
                    usage=usage,
                )
                return
            yield StreamDelta(text="Auto-limits and idle wait verified.", usage=usage)
            return

        self.observed_max_tokens.append(max_tokens)
        yield StreamDelta(
            tool_calls=[{"id": "wd", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] ok"}}}],
            usage=usage,
        )


@pytest.mark.asyncio
async def test_coordinator_auto_limits_swarm_limits_and_instant_idle_wait(tmp_path: Path):
    import time

    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat", swarm_max_steps_per_worker=36)
    store = SQLiteStore(tmp_path / "limits.db")
    board = SwarmBoard(store)
    router = _AutoLimitsAndWaitRouter(settings)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=board,
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="turbo",
        max_coordinator_steps=4,
    )

    t0 = time.monotonic()
    events = [ev async for ev in coord.run_stream("Test auto limits", session_id="s_lim", swarm_id="sw_lim")]
    elapsed = time.monotonic() - t0

    assert any("event: done" in e for e in events)
    # swarm_wait(timeout=300) on idle worker returned immediately, not after 300s!
    assert elapsed < 5.0
    assert "No workers are currently active" in router.wait_when_idle_obs

    logs_coord = store.get_swarm_logs("sw_lim", member_name="coordinator")
    add_res = next(e for e in logs_coord if e["event_type"] == "tool_result" and e["payload"]["tool"] == "swarm_add")
    add_data = json.loads(add_res["payload"]["output"])
    assert add_data[0]["max_steps"] >= 60

    lim_res = next(e for e in logs_coord if e["event_type"] == "tool_result" and e["payload"]["tool"] == "swarm_limits")
    assert '"max_steps": 58' in lim_res["payload"]["output"]
    assert '"output_tokens": 6144' in lim_res["payload"]["output"]
    store.close()



