"""Tests for Level 4 Episodic Memory, relevance ranking, API endpoints, and ToolLoop/ChatEngine wiring."""
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

import app.memory.project_memory as pm_module
from app.config.settings import Settings, get_settings
from app.database.sqlite_store import SQLiteStore
from app.llm.base import StreamDelta, TokenUsage
from app.llm.router import LLMRouter
from app.main import app
from app.memory.project_memory import MemoryService, get_memory_service
from app.memory.session_manager import SessionManager, get_session_manager
from app.orchestrator.chat_engine import ChatEngine
from app.orchestrator.tool_loop import ToolLoop
from app.security.approval_manager import ApprovalManager
from app.tools.registry import ToolRegistry


def test_episodic_memory_persistence_and_deduplication_across_restarts(tmp_path: Path):
    """Episodic memory persists across SQLiteStore restarts and increments hit_count on duplicate (workspace, kind, title)."""
    db_file = tmp_path / "episodic_restart.db"
    ws = tmp_path / "repo"
    ws.mkdir()

    store1 = SQLiteStore(db_file)
    mem1 = MemoryService(store=store1)

    ep1 = mem1.record_episode(
        workspace_root=str(ws),
        kind="verified_command",
        title="pytest tests/test_auth.py",
        detail="Initial pass",
        tags=["pytest"],
        file_paths=["tests/test_auth.py"],
        source_swarm_id="swarm_1",
        confidence=0.8,
    )
    assert ep1["hit_count"] == 1
    assert ep1["tags"] == ["pytest"]

    # Upsert same (workspace_root, kind, title) with trailing slash / unnormalized path
    ep2 = mem1.record_episode(
        workspace_root=str(ws) + "/",
        kind="verified_command",
        title="pytest tests/test_auth.py",
        detail="Verified again after refactor",
        tags=["auth", "ci"],
        file_paths=["app/auth.py"],
        source_swarm_id="swarm_2",
        confidence=0.95,
    )
    assert ep2["hit_count"] == 2
    assert ep2["detail"] == "Verified again after refactor"
    assert set(ep2["tags"]) == {"pytest", "auth", "ci"}
    assert set(ep2["file_paths"]) == {"tests/test_auth.py", "app/auth.py"}
    assert ep2["confidence"] == pytest.approx(0.95)
    store1.close()

    # Restart store and verify persisted state
    store2 = SQLiteStore(db_file)
    mem2 = MemoryService(store=store2)
    episodes = mem2.get_episodes(workspace_root=str(ws))
    assert len(episodes) == 1
    assert episodes[0]["hit_count"] == 2
    assert episodes[0]["source_swarm_id"] == "swarm_2"
    store2.close()


def test_relevance_ranking_and_workspace_isolation(tmp_path: Path):
    """query_relevant_memory scores matching keywords & file paths higher and isolates workspaces."""
    store = SQLiteStore(tmp_path / "rank.db")
    mem = MemoryService(store=store)
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()

    mem.record_episode(
        workspace_root=str(ws_a),
        kind="file_hotspot",
        title="backend/app/services/deepdive.py",
        detail="1685 lines; use symbol outline before editing transaction aggregation.",
        tags=["deepdive", "large_file"],
        file_paths=["backend/app/services/deepdive.py"],
    )
    mem.record_episode(
        workspace_root=str(ws_a),
        kind="error_fix",
        title="Fix CSS grid overflow in TopNav.tsx",
        detail="Added flex-wrap and min-width: 0 on nav container.",
        tags=["frontend", "css"],
        file_paths=["frontend/src/TopNav.tsx"],
    )
    mem.record_episode(
        workspace_root=str(ws_b),
        kind="error_fix",
        title="Unrelated workspace B deepdive fix",
        detail="Should never appear in ws_a results.",
        tags=["deepdive"],
        file_paths=["backend/app/services/deepdive.py"],
    )
    mem.add_project_convention(str(ws_a), "Always run ruff before pytest")
    t_id = mem.start_task("s1", str(ws_a), "Inspect deepdive.py aggregation bug")
    mem.record_tool_step(t_id, "read deepdive.py", success=True, referenced_file="backend/app/services/deepdive.py")
    mem.finish_task(t_id, "completed")

    ranked = mem.query_relevant_memory(str(ws_a), query="Fix bug in deepdive.py", limit=5)
    assert ranked
    assert all("workspace B" not in item["title"] for item in ranked)
    top_two_titles = [item["title"] for item in ranked[:2]]
    assert "backend/app/services/deepdive.py" in top_two_titles
    assert "Fix CSS grid overflow in TopNav.tsx" not in top_two_titles

    ranked_specific = mem.query_relevant_memory(
        str(ws_a), query="symbol outline transaction aggregation in deepdive.py", limit=5
    )
    assert ranked_specific[0]["title"] == "backend/app/services/deepdive.py"

    # Workspace tasks inspection & full workspace clear
    ws_tasks = mem.get_workspace_tasks(str(ws_a))
    assert len(ws_tasks) == 1
    assert ws_tasks[0]["objective"] == "Inspect deepdive.py aggregation bug"

    cleared = mem.clear_all_workspace_memory(str(ws_a))
    assert cleared["deleted_episodes"] == 2
    assert cleared["deleted_tasks"] == 1
    assert mem.get_episodes(str(ws_a)) == []
    assert mem.get_workspace_tasks(str(ws_a)) == []
    assert mem.get_project_memory(str(ws_a)) is None
    # ws_b remains untouched
    assert len(mem.get_episodes(str(ws_b))) == 1
    store.close()


def test_compact_prompt_memory_cap_and_backward_compatibility(tmp_path: Path):
    """get_compact_prompt_memory works with 1 arg or (workspace, query) and respects ~1200 char cap."""
    store = SQLiteStore(tmp_path / "compact.db")
    mem = MemoryService(store=store)
    ws = tmp_path / "proj"
    ws.mkdir()

    for i in range(6):
        mem.add_project_convention(str(ws), f"Convention #{i}: " + "x" * 100)
        mem.add_architectural_decision(str(ws), f"Decision #{i}: " + "y" * 100)
        mem.record_episode(
            workspace_root=str(ws),
            kind="verified_command",
            title=f"cmd_{i}",
            detail="z" * 100,
        )
        mem.record_episode(
            workspace_root=str(ws),
            kind="error_fix",
            title=f"fix_{i}",
            detail="w" * 120,
            file_paths=[f"src/mod_{i}.py"],
        )

    # Backward-compatible 1-arg call
    snippet_no_query = mem.get_compact_prompt_memory(str(ws))
    assert snippet_no_query
    assert len(snippet_no_query) <= 1200
    assert "Conventions:" in snippet_no_query

    # Query-guided call prioritizes matching error_fix
    snippet_targeted = mem.get_compact_prompt_memory(str(ws), "Fix src/mod_4.py")
    assert len(snippet_targeted) <= 1200
    assert "fix_4" in snippet_targeted
    store.close()


@pytest.mark.asyncio
async def test_memory_api_episodic_and_task_clearing_endpoints(tmp_path: Path):
    """Verify /api/memory/episodic (GET/POST/DELETE) and DELETE /api/memory/tasks with workspace normalization."""
    store = SQLiteStore(tmp_path / "api_v2.db")
    sess_mgr = SessionManager(store=store)
    mem_svc = MemoryService(store=store)
    ws_default = tmp_path / "active_ws"
    ws_other = tmp_path / "other_ws"
    ws_default.mkdir()
    ws_other.mkdir()
    test_settings = Settings(workspace_root=str(ws_default))

    t1 = mem_svc.start_task("sess-1", str(ws_default), "Task in default ws")
    mem_svc.finish_task(t1, "completed")
    t2 = mem_svc.start_task("sess-2", str(ws_other), "Task in other ws")
    mem_svc.finish_task(t2, "completed")

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_session_manager] = lambda: sess_mgr
    app.dependency_overrides[get_memory_service] = lambda: mem_svc

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # POST without workspace_root defaults to settings.get_effective_workspace()
            r_post = await client.post(
                "/api/memory/episodic",
                json={
                    "kind": "verified_command",
                    "title": "ruff check .",
                    "detail": "Ruff passes cleanly in backend",
                    "tags": ["lint", "ruff"],
                    "file_paths": ["backend/app/main.py"],
                },
            )
            assert r_post.status_code == 200
            body_post = r_post.json()
            assert body_post["workspace_root"] == str(ws_default.resolve())
            assert body_post["episode"]["hit_count"] == 1

            # POST into other workspace
            r_other = await client.post(
                "/api/memory/episodic",
                json={
                    "workspace_root": str(ws_other),
                    "kind": "file_hotspot",
                    "title": "other_big.py",
                    "detail": "800 lines",
                },
            )
            assert r_other.status_code == 200

            # GET default workspace episodic with query
            r_get = await client.get("/api/memory/episodic", params={"query": "ruff main.py", "limit": 10})
            assert r_get.status_code == 200
            eps = r_get.json()["episodes"]
            assert len(eps) == 1
            assert eps[0]["title"] == "ruff check ."

            # DELETE episodic for default workspace only
            r_del_ep = await client.delete("/api/memory/episodic")
            assert r_del_ep.status_code == 200
            assert r_del_ep.json()["deleted"] == 1
            assert mem_svc.get_episodes(str(ws_default)) == []
            assert len(mem_svc.get_episodes(str(ws_other))) == 1

            # DELETE tasks for default workspace only
            r_del_tasks = await client.delete("/api/memory/tasks")
            assert r_del_tasks.status_code == 200
            assert r_del_tasks.json()["deleted"] == 1
            assert mem_svc.get_workspace_tasks(str(ws_default)) == []
            assert len(mem_svc.get_workspace_tasks(str(ws_other))) == 1

            # DELETE all across workspaces
            r_del_all = await client.delete("/api/memory/episodic", params={"all": "true"})
            assert r_del_all.status_code == 200
            assert r_del_all.json()["deleted"] == 1
    finally:
        app.dependency_overrides.clear()
        store.close()


@pytest.mark.asyncio
async def test_tool_loop_memory_isolation_injection_and_recording(tmp_path: Path, monkeypatch):
    """ToolLoop defaults to session_manager.store (never global DB), injects memory, and records checks/outcomes."""
    called_global = False

    def _forbidden_global_getter():
        nonlocal called_global
        called_global = True
        raise AssertionError("ToolLoop must never call get_memory_service() by default")

    monkeypatch.setattr(pm_module, "get_memory_service", _forbidden_global_getter)

    ws = tmp_path / "workspace"
    ws.mkdir()
    big_file = ws / "big_mod.py"
    big_file.write_text("\n".join(f"x_{i} = {i}" for i in range(420)), encoding="utf-8")

    store = SQLiteStore(tmp_path / "isolated_tool_loop.db")
    sess_mgr = SessionManager(store=store)
    mem_svc = MemoryService(store=store)
    mem_svc.add_project_convention(str(ws), "Use pathlib.Path instead of os.path")

    seen_system_prompts: list[str] = []

    class _MemoryScriptedRouter(LLMRouter):
        def __init__(self, settings: Settings):
            super().__init__(settings=settings)
            self.step = 0

        async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
            self.step += 1
            seen_system_prompts.append(messages[0]["content"])
            if self.step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": {"path": "big_mod.py"}},
                        }
                    ],
                    usage=TokenUsage(input_tokens=10, output_tokens=5),
                )
                return
            if self.step == 2:
                yield StreamDelta(
                    tool_calls=[
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {
                                "name": "create_file",
                                "arguments": {"path": "helper.py", "content": "def ok():\n    return True\n"},
                            },
                        }
                    ],
                    usage=TokenUsage(input_tokens=10, output_tokens=5),
                )
                return
            if self.step == 3:
                yield StreamDelta(
                    tool_calls=[
                        {
                            "id": "c3",
                            "type": "function",
                            "function": {
                                "name": "run_checks",
                                "arguments": {"tool": "py_compile", "target": "helper.py"},
                            },
                        }
                    ],
                    usage=TokenUsage(input_tokens=10, output_tokens=5),
                )
                return
            yield StreamDelta(text="Created helper.py and verified py_compile.", usage=TokenUsage(input_tokens=10, output_tokens=5))

    settings = Settings(workspace_root=str(ws), active_provider="deepseek", active_model="deepseek-chat")
    registry = ToolRegistry(workspace_root=ws, approval_manager=ApprovalManager(), approval_mode="turbo")
    loop = ToolLoop(
        workspace_root=ws,
        ollama_client=None,
        registry=registry,
        settings=settings,
        session_manager=sess_mgr,
        max_steps=6,
        llm_router=_MemoryScriptedRouter(settings),
    )

    assert loop.memory_service.store is store
    assert called_global is False

    events = [ev async for ev in loop.run_stream("Check big_mod.py and add helper.py", session_id="tl-mem")]
    assert any(ev.startswith("event: done\n") for ev in events)
    assert called_global is False

    # Verify memory was injected into system prompt
    assert seen_system_prompts
    assert "PERSISTENT PROJECT MEMORY:" in seen_system_prompts[0]
    assert "Use pathlib.Path instead of os.path" in seen_system_prompts[0]

    # Verify ToolLoop recorded hotspot, verified_command, and swarm_outcome into isolated store
    episodes = mem_svc.get_episodes(str(ws))
    kinds = {ep["kind"] for ep in episodes}
    assert "file_hotspot" in kinds
    assert "verified_command" in kinds
    assert "swarm_outcome" in kinds
    assert any(ep["title"] == "big_mod.py" for ep in episodes if ep["kind"] == "file_hotspot")
    store.close()


@pytest.mark.asyncio
async def test_chat_engine_injects_project_memory_readonly(tmp_path: Path):
    """ChatEngine injects persistent memory when present and leaves prompt unchanged when empty."""
    ws = tmp_path / "chat_ws"
    ws.mkdir()
    store = SQLiteStore(tmp_path / "chat_mem.db")
    sess_mgr = SessionManager(store=store)
    mem_svc = MemoryService(store=store)
    settings = Settings(workspace_root=str(ws))

    engine = ChatEngine(settings=settings, ollama_client=AsyncMock(), session_manager=sess_mgr, memory_service=mem_svc)

    # Empty memory -> no [PROJECT MEMORY] section
    msgs_empty = await engine.prepare_messages("s1", "hello")
    assert "[PROJECT MEMORY]" not in msgs_empty[0]["content"]

    # With episodic/project memory -> injected read-only
    mem_svc.add_project_convention(str(ws), "Use async httpx clients in tests")
    mem_svc.record_episode(str(ws), "verified_command", "pytest -q", "All unit tests pass")
    msgs_with_mem = await engine.prepare_messages("s1", "How should I run tests?")
    assert "[PROJECT MEMORY]" in msgs_with_mem[0]["content"]
    assert "Use async httpx clients in tests" in msgs_with_mem[0]["content"]
    assert "pytest -q" in msgs_with_mem[0]["content"]
    store.close()
