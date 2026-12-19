"""Tests for model context window lookup, token estimation, and context_warning SSE emission."""
import json
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from app.config.settings import Settings, get_settings
from app.llm.base import StreamDelta, TokenUsage
from app.llm.ollama_client import get_ollama_client
from app.llm.providers import get_model_context_window
from app.llm.router import LLMRouter
from app.main import app
from app.memory.project_memory import MemoryService
from app.memory.session_manager import SessionManager, get_session_manager
from app.orchestrator.agent import AgentOrchestrator
from app.orchestrator.tool_helpers import (
    build_context_warning,
    check_context_warning,
    estimate_messages_tokens,
)
from app.orchestrator.tool_loop import ToolLoop
from app.security.approval_manager import ApprovalManager
from app.tools.registry import ToolRegistry


def _parse_sse_events(raw_chunks: list[str] | str) -> list[tuple[str, dict]]:
    text = "".join(raw_chunks) if isinstance(raw_chunks, list) else raw_chunks
    events: list[tuple[str, dict]] = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        data_obj: dict = {}
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_obj = json.loads(line[5:].strip())
        if ev_name:
            events.append((ev_name, data_obj))
    return events


def test_get_model_context_window():
    assert get_model_context_window("deepseek", "deepseek-chat") == 1000000
    assert get_model_context_window("deepseek", "deepseek-reasoner") == 1000000
    assert get_model_context_window("deepseek", "deepseek-v4", fallback=4096) == 1000000
    assert get_model_context_window("gemini", "gemini-2.5-flash") == 1048576
    assert get_model_context_window("anthropic", "claude-sonnet-4-20250514") == 200000
    assert get_model_context_window("openai", "gpt-4.1") == 1047576
    assert get_model_context_window("openrouter", "deepseek/deepseek-chat-v3-0324") == 128000
    assert get_model_context_window("ollama", "granite4.2:3b", fallback=4096) == 4096
    assert get_model_context_window("unknown", "custom-model", fallback=32768) == 32768
    assert get_model_context_window("", "deepseek-chat") == 1000000


def test_estimate_messages_tokens():
    assert estimate_messages_tokens([]) == 0
    assert estimate_messages_tokens([{"role": "user", "content": "a" * 400}]) == 100
    with_extras = [
        {
            "role": "assistant",
            "content": "b" * 200,
            "reasoning_content": "c" * 200,
            "tool_calls": [{"id": "1", "function": {"name": "read_file", "arguments": {"path": "x.py"}}}],
        }
    ]
    assert estimate_messages_tokens(with_extras) > 100


def test_build_and_check_context_warning():
    assert build_context_warning(1000, 0) is None
    assert build_context_warning(0, 4096) is None
    assert build_context_warning(749, 1000) is None

    warn = build_context_warning(750, 1000, model="deepseek-chat", source="chat")
    assert warn is not None
    assert warn["level"] == "warning"
    assert warn["input_tokens"] == 750
    assert warn["context_window"] == 1000
    assert warn["usage_pct"] == 75.0
    assert warn["model"] == "deepseek-chat"
    assert warn["source"] == "chat"
    assert "new conversation" in warn["message"].lower()

    crit = build_context_warning(900, 1000, model="deepseek-chat", source="assistant")
    assert crit is not None
    assert crit["level"] == "critical"
    assert crit["usage_pct"] == 90.0
    assert "new conversation" in crit["message"].lower()

    # Escalation & deduplication
    assert check_context_warning(800, 1000, last_level="warning") is None
    escalated = check_context_warning(920, 1000, last_level="warning")
    assert escalated is not None and escalated["level"] == "critical"
    assert check_context_warning(980, 1000, last_level="critical") is None


@pytest.mark.asyncio
async def test_tool_loop_emits_context_warning_and_escalates_without_spam(tmp_path):
    class _UsageRouter(LLMRouter):
        def __init__(self, settings: Settings):
            super().__init__(settings=settings)
            self.step = 0

        async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
            self.step += 1
            if self.step == 1:
                # 760000 / 1000000 = 76.0% -> warning
                yield StreamDelta(
                    tool_calls=[{"id": "c1", "type": "function", "function": {"name": "list_files", "arguments": {"directory": "."}}}],
                    usage=TokenUsage(input_tokens=760000, output_tokens=20),
                )
            elif self.step == 2:
                # 800000 / 1000000 = 80.0% -> still warning, should NOT emit duplicate
                yield StreamDelta(
                    tool_calls=[{"id": "c2", "type": "function", "function": {"name": "list_files", "arguments": {"directory": "."}}}],
                    usage=TokenUsage(input_tokens=800000, output_tokens=20),
                )
            else:
                # 920000 / 1000000 = 92.0% -> escalates to critical
                yield StreamDelta(
                    text="Done inspecting.",
                    usage=TokenUsage(input_tokens=920000, output_tokens=20),
                )

    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    mgr = SessionManager()
    registry = ToolRegistry(workspace_root=tmp_path, approval_manager=ApprovalManager(), approval_mode="turbo")
    loop = ToolLoop(
        workspace_root=tmp_path,
        ollama_client=None,
        registry=registry,
        settings=settings,
        session_manager=mgr,
        max_steps=4,
        llm_router=_UsageRouter(settings),
    )

    raw = [ev async for ev in loop.run_stream("List files", session_id="cw-tool-1")]
    events = _parse_sse_events(raw)
    warnings = [payload for name, payload in events if name == "context_warning"]
    assert len(warnings) == 2
    assert warnings[0]["level"] == "warning"
    assert warnings[0]["source"] == "assistant"
    assert warnings[1]["level"] == "critical"


@pytest.mark.asyncio
async def test_tool_loop_falls_back_to_message_estimation_when_input_tokens_zero(tmp_path):
    class _ZeroUsageOllamaRouter(LLMRouter):
        async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
            yield StreamDelta(text="Okay", usage=TokenUsage(input_tokens=0, output_tokens=5))

    settings = Settings(
        workspace_root=str(tmp_path),
        active_provider="ollama",
        active_model="granite4.2:3b",
        context_window=1000,
    )
    mgr = SessionManager()
    mgr.add_message("cw-tool-est", "user", "x" * 3400)  # ~850 tokens >= 75% of 1000
    registry = ToolRegistry(workspace_root=tmp_path, approval_manager=ApprovalManager(), approval_mode="turbo")
    loop = ToolLoop(
        workspace_root=tmp_path,
        ollama_client=None,
        registry=registry,
        settings=settings,
        session_manager=mgr,
        max_steps=2,
        llm_router=_ZeroUsageOllamaRouter(settings),
    )

    raw = [ev async for ev in loop.run_stream("Continue", session_id="cw-tool-est")]
    events = _parse_sse_events(raw)
    warnings = [payload for name, payload in events if name == "context_warning"]
    assert len(warnings) == 1
    assert warnings[0]["context_window"] == 1000
    assert warnings[0]["level"] in {"warning", "critical"}


@pytest.mark.asyncio
async def test_agent_orchestrator_emits_context_warning(tmp_path):
    settings = Settings(
        workspace_root=str(tmp_path),
        active_provider="ollama",
        active_model="granite4.2:3b",
        context_window=1000,
    )
    mock_ollama = AsyncMock()
    responses = iter([
        json.dumps({
            "objective": "Test",
            "required_changes": [],
            "files_to_create": [],
            "files_to_modify": [],
            "dependencies": [],
            "testing_strategy": "none",
            "potential_risks": [],
        }),
        json.dumps({
            "thought": "Done",
            "action": "final_answer",
            "report": {"summary": "Completed"},
        }),
    ])

    async def fake_complete(**kwargs):
        return next(responses)

    mock_ollama.chat_complete = fake_complete

    orch = AgentOrchestrator(
        workspace_root=tmp_path,
        ollama_client=mock_ollama,
        approval_manager=ApprovalManager(),
        settings=settings,
        memory_service=MemoryService(),
        approval_mode="turbo",
    )

    long_prompt = "implement feature " + ("detail " * 500)  # > 3600 chars -> > 900 tokens on 1000 window
    raw = [ev async for ev in orch.run_task_stream(long_prompt, session_id="cw-agent", max_iterations=2)]
    events = _parse_sse_events(raw)
    warnings = [payload for name, payload in events if name == "context_warning"]
    assert len(warnings) == 1
    assert warnings[0]["source"] == "agent"
    assert warnings[0]["level"] == "critical"


@pytest.mark.asyncio
async def test_chat_api_emits_context_warning_from_history_and_usage(tmp_path):
    mock_ollama = AsyncMock()

    async def mock_chat_stream(messages, model=None, temperature=0.1, cancel_event=None):
        yield "Hi"

    mock_ollama.chat_stream = mock_chat_stream
    mgr = SessionManager()
    # Populate history so estimated tokens exceed 75% of 1000-token context_window
    mgr.add_message("cw-chat", "user", "a" * 3200)
    settings = Settings(
        workspace_root=str(tmp_path),
        active_provider="ollama",
        active_model="granite4.2:3b",
        context_window=1000,
    )

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama
    app.dependency_overrides[get_session_manager] = lambda: mgr

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            res = await client.post(
                "/api/chat",
                json={"session_id": "cw-chat", "message": "Next question"},
            )
            assert res.status_code == 200
            events = _parse_sse_events(res.text)
            warnings = [payload for name, payload in events if name == "context_warning"]
            assert len(warnings) == 1
            assert warnings[0]["source"] == "chat"
            assert warnings[0]["level"] == "warning"
            assert warnings[0]["context_window"] == 1000
            assert "new conversation" in warnings[0]["message"].lower()
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_chat_api_emits_context_warning_from_done_usage(tmp_path, monkeypatch):
    from app.orchestrator.chat_engine import ChatEngine

    async def fake_stream_sse(self, session_id, user_prompt, model=None, cancel_event=None, system_prompt=None):
        yield f'event: start\ndata: {json.dumps({"session_id": session_id, "provider": "deepseek", "model": "deepseek-chat"})}\n\n'
        yield f'event: token\ndata: {json.dumps({"token": "Hello"})}\n\n'
        yield f'event: done\ndata: {json.dumps({"session_id": session_id, "full_text": "Hello", "usage": {"input_tokens": 920000, "output_tokens": 10}})}\n\n'

    monkeypatch.setattr(ChatEngine, "stream_sse", fake_stream_sse)

    mgr = SessionManager()
    settings = Settings(
        workspace_root=str(tmp_path),
        active_provider="deepseek",
        active_model="deepseek-chat",
    )
    mock_ollama = AsyncMock()
    # Make resolve_target treat this as deepseek by using a real-type or monkeypatching resolve_target;
    # wait: LLMRouter falls back to ollama when ollama_client is AsyncMock, so let's monkeypatch resolve_target too.
    monkeypatch.setattr(
        "app.llm.router.LLMRouter.resolve_target",
        lambda self, model=None, provider=None: ("deepseek", "deepseek-chat"),
    )

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama
    app.dependency_overrides[get_session_manager] = lambda: mgr

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            res = await client.post(
                "/api/chat",
                json={"session_id": "cw-chat-usage", "message": "Hi"},
            )
            assert res.status_code == 200
            events = _parse_sse_events(res.text)
            event_names = [name for name, _ in events]
            assert "context_warning" in event_names
            assert event_names.index("context_warning") < event_names.index("done")
            warn = next(p for n, p in events if n == "context_warning")
            assert warn["level"] == "critical"
            assert warn["input_tokens"] == 920000
            assert warn["context_window"] == 1000000
            assert warn["model"] == "deepseek-chat"
    finally:
        app.dependency_overrides.clear()
