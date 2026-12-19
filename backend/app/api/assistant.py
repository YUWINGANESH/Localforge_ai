"""Unified assistant endpoint supporting normal tool-calling turns and /swarm, /plan, /new commands."""
import json
import logging
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.config.settings import Settings, get_settings
from app.database.sqlite_store import SQLiteStore, get_sqlite_store
from app.llm.ollama_client import OllamaClient, get_ollama_client
from app.llm.router import LLMRouter
from app.memory.project_memory import MemoryService, get_memory_service
from app.memory.session_manager import SessionManager, get_session_manager
from app.orchestrator.agent import AgentOrchestrator
from app.orchestrator.concurrency import active_task_lock
from app.orchestrator.tool_loop import ToolLoop
from app.schemas.chat import AssistantRequest, StopChatRequest
from app.security.approval_manager import ApprovalManager, get_approval_manager
from app.security.approval_policy import resolve_approval_mode
from app.swarm import SwarmBoard, SwarmCoordinator, get_swarm_board
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/assistant", tags=["Assistant"])

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _sse(event_type: str, data: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"


def _parse_slash_command(prompt: str) -> tuple[str | None, str]:
    stripped = prompt.strip()
    if not stripped.startswith("/"):
        return None, stripped
    parts = stripped.split(None, 1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    return cmd, arg


@router.post("")
async def assistant_stream(
    payload: AssistantRequest,
    settings: Settings = Depends(get_settings),
    ollama_client: OllamaClient = Depends(get_ollama_client),
    approval_manager: ApprovalManager = Depends(get_approval_manager),
    session_manager: SessionManager = Depends(get_session_manager),
    memory_service: MemoryService = Depends(get_memory_service),
    store: SQLiteStore = Depends(get_sqlite_store),
    board: SwarmBoard = Depends(get_swarm_board),
):
    """
    Stream one assistant turn or slash-command workflow.

    Supports:
    - `/swarm <goal>`: parallel multi-agent coordinator + workers + verifier
    - `/plan <goal>`: structured planning + ReAct execution
    - `/new`: reset session conversation
    - default: model-driven ToolLoop across configured cloud/local providers
    """
    session_id = payload.session_id or "default"
    user_prompt = payload.message.strip()

    if not user_prompt:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Message cannot be empty.")

    cmd, arg = _parse_slash_command(user_prompt)

    if cmd == "/new":
        session_manager.clear_session(session_id)

        async def new_stream() -> AsyncIterator[str]:
            yield _sse("route", {"mode": "command", "command": "/new"})
            yield _sse("token", {"token": "Started a fresh conversation session."})
            yield _sse("done", {"status": "completed"})

        return StreamingResponse(new_stream(), media_type="text/event-stream", headers=SSE_HEADERS)

    session_manager.add_message(session_id, "user", user_prompt)
    cancel_event = session_manager.register_cancel_event(session_id)
    workspace_root = settings.get_effective_workspace()
    llm_router = LLMRouter(settings=settings, ollama_client=ollama_client)
    effective_mode = resolve_approval_mode(
        payload.approval_mode,
        auto_approve=payload.auto_approve,
        fallback_mode=settings.approval_mode,
    )

    if cmd == "/swarm":
        goal = arg or "Analyze the workspace, identify top improvements or issues, and propose verified fixes."
        swarm_id = f"swarm_{uuid.uuid4().hex[:10]}"
        coordinator = SwarmCoordinator(
            workspace_root=workspace_root,
            llm_router=llm_router,
            settings=settings,
            store=store,
            board=board,
            approval_manager=approval_manager,
            session_manager=session_manager,
            memory_service=memory_service,
            auto_approve=payload.auto_approve,
            approval_mode=effective_mode,
        )

        async def swarm_stream() -> AsyncIterator[str]:
            try:
                # Note: Swarm runs do NOT acquire the single-task lock so multiple workers run concurrently.
                async for chunk in coordinator.run_stream(
                    goal,
                    session_id=session_id,
                    swarm_id=swarm_id,
                    model=payload.model,
                    cancel_event=cancel_event,
                ):
                    yield chunk
            except Exception as exc:  # pragma: no cover - defensive stream guard
                logger.exception("Swarm assistant stream failed: %s", exc)
                yield _sse("error", {"error": str(exc)})
                yield _sse("done", {"status": "failed"})
            finally:
                cancel_event.set()
                session_manager.unregister_cancel_event(session_id)

        return StreamingResponse(swarm_stream(), media_type="text/event-stream", headers=SSE_HEADERS)

    if cmd == "/plan":
        goal = arg or "Analyze the workspace and create a structured implementation plan."
        orchestrator = AgentOrchestrator(
            workspace_root=workspace_root,
            ollama_client=ollama_client,
            approval_manager=approval_manager,
            settings=settings,
            memory_service=memory_service,
            auto_approve=payload.auto_approve,
            approval_mode=effective_mode,
        )

        async def plan_stream() -> AsyncIterator[str]:
            try:
                if active_task_lock.locked():
                    yield _sse("error", {"error": "A task is already running. Stop it before starting another."})
                    yield _sse("done", {"status": "rejected"})
                    return
                yield _sse("route", {"mode": "agent", "source": "slash_command", "command": "/plan"})
                async with active_task_lock:
                    async for chunk in orchestrator.run_task_stream(
                        prompt=goal,
                        session_id=session_id,
                        model=payload.model,
                        max_iterations=payload.max_iterations,
                        cancel_event=cancel_event,
                    ):
                        yield chunk
            except Exception as exc:
                logger.exception("/plan assistant stream failed: %s", exc)
                yield _sse("error", {"error": str(exc)})
                yield _sse("done", {"status": "failed"})
            finally:
                cancel_event.set()
                session_manager.unregister_cancel_event(session_id)

        return StreamingResponse(plan_stream(), media_type="text/event-stream", headers=SSE_HEADERS)

    registry = ToolRegistry(
        workspace_root=workspace_root,
        approval_manager=approval_manager,
        auto_approve=payload.auto_approve,
        approval_mode=effective_mode,
    )
    loop = ToolLoop(
        workspace_root=workspace_root,
        ollama_client=ollama_client,
        registry=registry,
        settings=settings,
        session_manager=session_manager,
        memory_service=memory_service,
        max_steps=payload.max_iterations,
        llm_router=llm_router,
    )

    async def event_stream() -> AsyncIterator[str]:
        try:
            if active_task_lock.locked():
                yield _sse(
                    "error",
                    {"error": "A task is already running. Stop it before starting another."},
                )
                yield _sse("done", {"status": "rejected"})
                return

            async with active_task_lock:
                async for chunk in loop.run_stream(
                    user_prompt,
                    session_id,
                    model=payload.model,
                    cancel_event=cancel_event,
                ):
                    yield chunk
        except Exception as exc:  # pragma: no cover - defensive stream guard
            logger.exception("Unified assistant stream failed: %s", exc)
            yield _sse("error", {"error": str(exc)})
            yield _sse("done", {"status": "failed"})
        finally:
            session_manager.unregister_cancel_event(session_id)

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=SSE_HEADERS)


@router.post("/stop")
async def stop_assistant(
    payload: StopChatRequest,
    session_manager: SessionManager = Depends(get_session_manager),
):
    """Cancel an in-flight answer or autonomous task."""
    stopped = session_manager.trigger_cancel(payload.session_id)
    return {"status": "stopped" if stopped else "not_active", "session_id": payload.session_id}
