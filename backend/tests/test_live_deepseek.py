"""Live DeepSeek API verification tests (skipped automatically if DEEPSEEK_API_KEY is unset)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.config.settings import Settings, get_settings
from app.database.sqlite_store import SQLiteStore, get_sqlite_store
from app.llm.router import LLMRouter
from app.main import app
from app.memory.session_manager import SessionManager, get_session_manager
from app.security.approval_manager import ApprovalManager, get_approval_manager
from app.swarm import SwarmBoard, SwarmCoordinator

_ENV_SETTINGS = Settings()
HAS_DEEPSEEK = bool(_ENV_SETTINGS.deepseek_api_key.strip())


@pytest.mark.skipif(not HAS_DEEPSEEK, reason="DEEPSEEK_API_KEY not configured in environment/.env")
@pytest.mark.asyncio
async def test_live_deepseek_streaming_and_usage():
    """Verify real DeepSeek API streaming chat and token/cost accounting."""
    settings = Settings(active_provider="deepseek", active_model="deepseek-chat")
    router = LLMRouter(settings=settings)
    try:
        chunks = [
            tok
            async for tok in router.chat_stream(
                [{"role": "user", "content": "Reply with exactly: LOCALFORGE_3_OK"}],
                model="deepseek-chat",
                temperature=0.0,
                usage_scope="live-chat",
            )
        ]
        full = "".join(chunks).strip()
        assert "LOCALFORGE_3_OK" in full
        usage = router.usage_tracker.get_scope("live-chat")
        assert usage["total_tokens"] > 0
        assert usage["cost_usd"] > 0
    finally:
        await router.aclose()


@pytest.mark.skipif(not HAS_DEEPSEEK, reason="DEEPSEEK_API_KEY not configured in environment/.env")
@pytest.mark.asyncio
async def test_live_deepseek_assistant_tool_loop(tmp_path: Path):
    """Verify real DeepSeek API drives workspace tools via /api/assistant."""
    (tmp_path / "hello.py").write_text("GREETING = 'Hello LocalForge 3.0'\n", encoding="utf-8")

    settings = Settings(
        workspace_root=str(tmp_path),
        active_provider="deepseek",
        active_model="deepseek-chat",
        deepseek_api_key=_ENV_SETTINGS.deepseek_api_key,
    )
    store = SQLiteStore(tmp_path / "live_assistant.db")
    mgr = SessionManager(store=store)

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_session_manager] = lambda: mgr
    app.dependency_overrides[get_approval_manager] = lambda: ApprovalManager()
    app.dependency_overrides[get_sqlite_store] = lambda: store

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test", timeout=60.0) as client:
            res = await client.post(
                "/api/assistant",
                json={
                    "session_id": "live-ds-tool",
                    "message": "Read hello.py and tell me the exact value of GREETING.",
                    "max_iterations": 5,
                    "auto_approve": True,
                },
            )
            assert res.status_code == 200
            assert "event: tool_call" in res.text
            assert '"tool": "read_file"' in res.text
            assert "Hello LocalForge 3.0" in res.text
            assert "event: done" in res.text
    finally:
        app.dependency_overrides.clear()
        store.close()


@pytest.mark.skipif(not HAS_DEEPSEEK, reason="DEEPSEEK_API_KEY not configured in environment/.env")
@pytest.mark.asyncio
async def test_live_deepseek_swarm_e2e(tmp_path: Path):
    """Verify real DeepSeek API orchestrates /swarm: coordinator -> workers -> land -> verifier -> report."""
    settings = Settings(
        workspace_root=str(tmp_path),
        active_provider="deepseek",
        active_model="deepseek-chat",
        deepseek_api_key=_ENV_SETTINGS.deepseek_api_key,
        swarm_max_concurrent_workers=3,
        swarm_max_steps_per_worker=10,
    )
    store = SQLiteStore(tmp_path / "live_swarm.db")
    board = SwarmBoard(store)
    approval_mgr = ApprovalManager()
    session_mgr = SessionManager(store=store)
    router = LLMRouter(settings=settings)

    coordinator = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=board,
        approval_manager=approval_mgr,
        session_manager=session_mgr,
        auto_approve=True,
        max_coordinator_steps=16,
        max_worker_steps=10,
    )

    goal = (
        "Create two files in parallel using 2 workers: "
        "(1) calc.py with def add(a, b) returning a + b, and "
        "(2) test_calc.py with a pytest test asserting add(2, 3) == 5. "
        "Wait for both workers to post [done], land both workspaces with swarm_land, "
        "have a verifier worker (workspace='inherit') run pytest on test_calc.py, "
        "kill finished workers, and summarize."
    )

    events: list[tuple[str, dict]] = []
    try:
        async for chunk in coordinator.run_stream(goal, session_id="live-swarm-sess", swarm_id="sw_live_ds"):
            lines = chunk.strip().split("\n")
            ev_type = lines[0].replace("event: ", "")
            ev_data = json.loads(lines[1].replace("data: ", ""))
            events.append((ev_type, ev_data))
    finally:
        await router.aclose()

    ev_names = [e[0] for e in events]
    assert "swarm_init" in ev_names
    assert "swarm_member" in ev_names
    assert "swarm_board" in ev_names
    assert "swarm_land" in ev_names
    assert "report" in ev_names
    assert "done" in ev_names

    assert (tmp_path / "calc.py").exists(), "Expected calc.py landed in workspace"
    assert (tmp_path / "test_calc.py").exists(), "Expected test_calc.py landed in workspace"

    members = store.get_swarm_members("sw_live_ds")
    assert len(members) >= 3  # coordinator + at least 2 workers
    board_msgs = store.read_swarm_board("sw_live_ds")
    assert any(m["is_done"] for m in board_msgs)

    store.close()


pytestmark = pytest.mark.live
