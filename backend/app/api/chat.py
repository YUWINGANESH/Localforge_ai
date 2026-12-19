"""Streaming chat API endpoints using Server-Sent Events (SSE)."""
import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse

from app.config.settings import Settings, get_settings
from app.llm.ollama_client import OllamaClient, get_ollama_client
from app.llm.providers import get_model_context_window
from app.memory.session_manager import SessionManager, get_session_manager
from app.orchestrator.chat_engine import ChatEngine
from app.orchestrator.tool_helpers import check_context_warning, estimate_messages_tokens
from app.schemas.chat import (
    ChatHistoryResponse,
    ChatRequest,
    StopChatRequest,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/chat", tags=["Chat"])

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


@router.post("")
async def chat_stream(
    payload: ChatRequest,
    settings: Settings = Depends(get_settings),
    ollama_client: OllamaClient = Depends(get_ollama_client),
    session_manager: SessionManager = Depends(get_session_manager),
):
    """
    Stream chat responses token-by-token via Server-Sent Events (SSE).

    Dedicated answer-only endpoint. The VS Code sidebar uses /api/assistant,
    which routes between answers and agent actions.
    """
    session_id = payload.session_id or "default"
    user_prompt = payload.message.strip()

    # Save user message into session history before building the prompt.
    session_manager.add_message(session_id, "user", user_prompt)
    cancel_event = session_manager.register_cancel_event(session_id)
    engine = ChatEngine(settings, ollama_client, session_manager)
    provider_id, target_model = engine.llm.resolve_target(model=payload.model)
    context_window = get_model_context_window(provider_id, target_model, settings.context_window)
    input_snapshot = [
        {"role": "system", "content": payload.system_prompt or ""},
        *[{"role": m.role, "content": m.content} for m in session_manager.get_messages(session_id)],
    ]
    estimated_input_tokens = estimate_messages_tokens(input_snapshot)

    async def sse_event_generator() -> AsyncIterator[str]:
        last_warning_level: str | None = None

        def _maybe_warning(input_tokens: int) -> str | None:
            nonlocal last_warning_level
            warn = check_context_warning(
                input_tokens,
                context_window,
                last_level=last_warning_level,
                model=target_model,
                source="chat",
            )
            if warn is None:
                return None
            last_warning_level = warn["level"]
            return f"event: context_warning\ndata: {json.dumps(warn)}\n\n"

        try:
            async for chunk in engine.stream_sse(
                session_id,
                user_prompt,
                model=payload.model,
                cancel_event=cancel_event,
                system_prompt=payload.system_prompt,
            ):
                if chunk.startswith("event: start\n"):
                    yield chunk
                    warn_sse = _maybe_warning(estimated_input_tokens)
                    if warn_sse:
                        yield warn_sse
                elif chunk.startswith("event: done\n"):
                    actual_input_tokens = 0
                    for line in chunk.splitlines():
                        if line.startswith("data:"):
                            try:
                                done_payload = json.loads(line[5:].strip())
                                actual_input_tokens = int(
                                    (done_payload.get("usage") or {}).get("input_tokens") or 0
                                )
                            except (ValueError, TypeError):
                                actual_input_tokens = 0
                            break
                    warn_sse = _maybe_warning(actual_input_tokens or estimated_input_tokens)
                    if warn_sse:
                        yield warn_sse
                    yield chunk
                else:
                    yield chunk
        finally:
            session_manager.unregister_cancel_event(session_id)

    return StreamingResponse(sse_event_generator(), media_type="text/event-stream", headers=SSE_HEADERS)


@router.post("/stop")
async def stop_chat(
    payload: StopChatRequest,
    session_manager: SessionManager = Depends(get_session_manager),
):
    """
    Signal immediate stop/cancellation for an active generation.
    """
    stopped = session_manager.trigger_cancel(payload.session_id)
    return {"status": "stopped" if stopped else "not_active", "session_id": payload.session_id}


@router.get("/history", response_model=ChatHistoryResponse)
async def get_chat_history(
    session_id: str = Query("default", description="Conversation session ID"),
    session_manager: SessionManager = Depends(get_session_manager),
) -> ChatHistoryResponse:
    """
    Retrieve message history for the given session.
    """
    messages = session_manager.get_messages(session_id)
    return ChatHistoryResponse(
        session_id=session_id,
        messages=messages,
        total_count=len(messages),
    )


@router.delete("/history")
async def clear_chat_history(
    session_id: str = Query("default", description="Conversation session ID"),
    session_manager: SessionManager = Depends(get_session_manager),
):
    """
    Clear message history for the given session.
    """
    cleared = session_manager.clear_session(session_id)
    return {"status": "cleared", "session_id": session_id, "cleared": cleared}
