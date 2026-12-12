"""Tests for the model-driven tool-calling assistant."""
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from app.config.settings import Settings, get_settings
from app.llm.ollama_client import get_ollama_client
from app.main import app
from app.memory.session_manager import SessionManager, get_session_manager
from app.security.approval_manager import ApprovalManager, get_approval_manager
from app.tools.registry import ToolRegistry


def test_ollama_tool_schemas_are_generated(tmp_path):
    """Registered tools must be exposed to the model as JSON function schemas."""
    registry = ToolRegistry(workspace_root=tmp_path, approval_manager=ApprovalManager())
    schemas = registry.get_ollama_tools()
    names = {schema["function"]["name"] for schema in schemas}

    assert {"list_files", "read_file", "search_code", "create_file", "edit_file", "run_tests"} <= names

    create = next(s for s in schemas if s["function"]["name"] == "create_file")
    assert create["type"] == "function"
    params = create["function"]["parameters"]
    assert params["type"] == "object"
    assert set(params["required"]) == {"path", "content"}
    assert params["properties"]["content"]["type"] == "string"

    list_files = next(s for s in schemas if s["function"]["name"] == "list_files")
    assert list_files["function"]["parameters"]["properties"]["max_files"]["type"] == "integer"

    subset = registry.get_ollama_tools(names=["list_files"])
    assert [schema["function"]["name"] for schema in subset] == ["list_files"]


@pytest.mark.asyncio
async def test_assistant_answers_without_tools(tmp_path):
    """A plain question streams prose, calls no tools, and is stored in history."""
    mock_ollama = AsyncMock()
    seen_messages = []

    async def fake_stream(messages, tools, model=None, cancel_event=None, tool_calls_out=None, num_predict=None):
        seen_messages.append(messages)
        yield "A list is mutable; a tuple is immutable."

    mock_ollama.chat_stream_with_tools = fake_stream
    mgr = SessionManager()
    settings = Settings(workspace_root=str(tmp_path))

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama
    app.dependency_overrides[get_session_manager] = lambda: mgr
    app.dependency_overrides[get_approval_manager] = lambda: ApprovalManager()

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/api/assistant",
                json={
                    "session_id": "answer-only",
                    "message": "what is the difference between a list and a tuple?",
                },
            )
            assert response.status_code == 200
            assert "event: token" in response.text
            assert "event: done" in response.text
            assert "event: tool_call" not in response.text
            assert "event: report" not in response.text

        messages = mgr.get_messages("answer-only")
        assert [m.role for m in messages] == ["user", "assistant"]
        assert messages[-1].content == "A list is mutable; a tuple is immutable."

        # The model was given the tool schemas and a prompt that forbids refusals.
        assert seen_messages
        system_message = seen_messages[0][0]
        assert system_message["role"] == "system"
        assert "never reply that you cannot access" in system_message["content"].lower()
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_assistant_calls_tools_and_reports(tmp_path):
    """A workspace question makes the model call a tool, then answer with evidence."""
    (tmp_path / "readme.md").write_text("hello", encoding="utf-8")

    mock_ollama = AsyncMock()
    calls = {"count": 0}
    captured_messages = []

    async def fake_stream(messages, tools, model=None, cancel_event=None, tool_calls_out=None, num_predict=None):
        calls["count"] += 1
        captured_messages.append([dict(m) for m in messages])
        if calls["count"] == 1:
            yield "Let me look at the workspace."
            tool_calls_out.append(
                {"function": {"name": "list_files", "arguments": {"directory": "."}}}
            )
        else:
            yield "The workspace contains readme.md."

    mock_ollama.chat_stream_with_tools = fake_stream
    mgr = SessionManager()
    settings = Settings(workspace_root=str(tmp_path))

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama
    app.dependency_overrides[get_session_manager] = lambda: mgr
    app.dependency_overrides[get_approval_manager] = lambda: ApprovalManager()

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/api/assistant",
                json={
                    "session_id": "tool-run",
                    "message": "can you see the files in the folder",
                    "max_iterations": 6,
                },
            )
            assert response.status_code == 200
            assert "event: route" in response.text
            assert '"mode": "agent"' in response.text
            assert "event: tool_call" in response.text
            assert '"tool": "list_files"' in response.text
            assert "event: tool_result" in response.text
            assert '"success": true' in response.text
            assert "event: report" in response.text
            assert "event: done" in response.text

        # The model saw the real tool output before producing its final answer.
        tool_messages = [m for m in captured_messages[1] if m.get("role") == "tool"]
        assert tool_messages, "tool observation must be fed back to the model"
        assert "readme.md" in tool_messages[0]["content"]

        messages = mgr.get_messages("tool-run")
        assert messages[-1].role == "assistant"
        assert messages[-1].content == "The workspace contains readme.md."
        assert sum(1 for m in messages if m.role == "user") == 1, "user prompt must not be duplicated"
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_assistant_stop_endpoint():
    """The unified stop endpoint cancels the registered session."""
    mgr = SessionManager()
    mgr.register_cancel_event("running-session")
    app.dependency_overrides[get_session_manager] = lambda: mgr

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/api/assistant/stop", json={"session_id": "running-session"})
            assert response.status_code == 200
            assert response.json()["status"] == "stopped"
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_tool_loop_emits_single_done_and_tracks_append_file(tmp_path):
    """ToolLoop reaching max_steps must emit done exactly once and track append_file."""
    from app.llm.base import StreamDelta, TokenUsage
    from app.llm.router import LLMRouter
    from app.orchestrator.tool_loop import ToolLoop

    class _StepLimitRouter(LLMRouter):
        def __init__(self, settings: Settings):
            super().__init__(settings=settings)
            self.step = 0

        async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
            self.step += 1
            if tools is None:
                yield StreamDelta(text="## What Was Built\n- app.py\n\n## How to Run This Project\n- python app.py", usage=TokenUsage(input_tokens=10, output_tokens=10))
                return
            if self.step == 1:
                yield StreamDelta(
                    tool_calls=[{"id": "tl_1", "type": "function", "function": {"name": "create_file", "arguments": {"path": "app.py", "content": "a = 1\n"}}}],
                    usage=TokenUsage(input_tokens=10, output_tokens=10),
                )
                return
            yield StreamDelta(
                tool_calls=[{"id": "tl_2", "type": "function", "function": {"name": "append_file", "arguments": {"path": "app.py", "content": "b = 2\n"}}}],
                usage=TokenUsage(input_tokens=10, output_tokens=10),
            )

    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    mgr = SessionManager()
    approval_mgr = ApprovalManager()
    registry = ToolRegistry(workspace_root=tmp_path, approval_manager=approval_mgr, approval_mode="turbo")
    loop = ToolLoop(
        workspace_root=tmp_path,
        ollama_client=None,
        registry=registry,
        settings=settings,
        session_manager=mgr,
        max_steps=2,
        llm_router=_StepLimitRouter(settings),
    )

    events = [ev async for ev in loop.run_stream("Write app.py in chunks", session_id="tl-sess")]
    done_events = [ev for ev in events if ev.startswith("event: done\n")]
    assert len(done_events) == 1
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "a = 1\nb = 2\n"
