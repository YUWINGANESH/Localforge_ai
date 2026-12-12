"""API endpoints for LocalForge-AI 3.0 multi-agent /swarm orchestration, board, and logs."""
from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config.settings import Settings, get_settings
from app.database.sqlite_store import SQLiteStore, get_sqlite_store
from app.llm.ollama_client import OllamaClient, get_ollama_client
from app.llm.router import LLMRouter
from app.memory.session_manager import SessionManager, get_session_manager
from app.security.approval_manager import ApprovalManager, get_approval_manager
from app.swarm import SwarmBoard, SwarmCoordinator, get_swarm_board

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/swarm", tags=["Swarm"])

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


class SwarmRunRequest(BaseModel):
    session_id: str = Field("default", description="Conversation session ID")
    goal: str = Field(..., min_length=1, description="Goal or task for the swarm")
    model: str | None = Field(None, description="Optional coordinator model override")
    auto_approve: bool = Field(False, description="Skip interactive approval gates")
    max_steps_per_worker: int | None = Field(None, ge=4, le=40)


class BoardPostRequest(BaseModel):
    sender: str = Field("user", description="Sender name")
    content: str = Field(..., min_length=1, description="Board message content")
    reply_to_seq: int | None = None


@router.post("/run")
async def run_swarm(
    payload: SwarmRunRequest,
    settings: Settings = Depends(get_settings),
    ollama_client: OllamaClient = Depends(get_ollama_client),
    approval_manager: ApprovalManager = Depends(get_approval_manager),
    session_manager: SessionManager = Depends(get_session_manager),
    store: SQLiteStore = Depends(get_sqlite_store),
    board: SwarmBoard = Depends(get_swarm_board),
):
    """Launch a multi-agent swarm and stream live coordinator, worker, board, and diff events."""
    swarm_id = f"swarm_{uuid.uuid4().hex[:10]}"
    session_id = payload.session_id or "default"
    session_manager.add_message(session_id, "user", f"/swarm {payload.goal}")
    cancel_event = session_manager.register_cancel_event(swarm_id)

    llm_router = LLMRouter(settings=settings, ollama_client=ollama_client)
    coordinator = SwarmCoordinator(
        workspace_root=settings.get_effective_workspace(),
        llm_router=llm_router,
        settings=settings,
        store=store,
        board=board,
        approval_manager=approval_manager,
        session_manager=session_manager,
        auto_approve=payload.auto_approve,
        max_worker_steps=payload.max_steps_per_worker,
    )

    async def event_stream() -> AsyncIterator[str]:
        try:
            async for chunk in coordinator.run_stream(
                payload.goal,
                session_id=session_id,
                swarm_id=swarm_id,
                model=payload.model,
                cancel_event=cancel_event,
            ):
                yield chunk
        finally:
            cancel_event.set()
            session_manager.unregister_cancel_event(swarm_id)

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=SSE_HEADERS)


@router.get("")
async def list_swarms(
    session_id: str | None = Query(None),
    limit: int = Query(20, ge=1, le=100),
    store: SQLiteStore = Depends(get_sqlite_store),
):
    """List recent swarms and their member counts."""
    swarms = store.list_swarms(session_id=session_id, limit=limit)
    for sw in swarms:
        sw["members"] = store.get_swarm_members(sw["swarm_id"])
    return {"swarms": swarms, "total_count": len(swarms)}


@router.get("/{swarm_id}")
async def get_swarm_detail(
    swarm_id: str,
    store: SQLiteStore = Depends(get_sqlite_store),
    board: SwarmBoard = Depends(get_swarm_board),
):
    """Return swarm overview, member roster, and recent board messages."""
    swarm = store.get_swarm(swarm_id)
    if not swarm:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Swarm '{swarm_id}' not found.")
    return {
        "swarm": swarm,
        "members": store.get_swarm_members(swarm_id),
        "board": [m.to_dict() for m in board.read_board(swarm_id, limit=200)],
    }


@router.get("/{swarm_id}/board")
async def get_swarm_board_messages(
    swarm_id: str,
    since_seq: int = Query(0, ge=0),
    limit: int = Query(200, ge=1, le=500),
    store: SQLiteStore = Depends(get_sqlite_store),
    board: SwarmBoard = Depends(get_swarm_board),
):
    """Read shared message board entries for a swarm."""
    if not store.get_swarm(swarm_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Swarm '{swarm_id}' not found.")
    msgs = board.read_board(swarm_id, since_seq=since_seq, limit=limit)
    return {"swarm_id": swarm_id, "messages": [m.to_dict() for m in msgs]}


@router.post("/{swarm_id}/board")
async def post_swarm_board_message(
    swarm_id: str,
    payload: BoardPostRequest,
    store: SQLiteStore = Depends(get_sqlite_store),
    board: SwarmBoard = Depends(get_swarm_board),
):
    """Post a message to the swarm board (wakes sleeping agents waiting on the board)."""
    if not store.get_swarm(swarm_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Swarm '{swarm_id}' not found.")
    msg = await board.post_message(
        swarm_id,
        payload.sender,
        payload.content,
        reply_to_seq=payload.reply_to_seq,
    )
    return {"status": "posted", "message": msg.to_dict()}


@router.get("/{swarm_id}/logs")
async def get_swarm_logs(
    swarm_id: str,
    member: str | None = Query(None),
    limit: int = Query(200, ge=1, le=1000),
    store: SQLiteStore = Depends(get_sqlite_store),
):
    """Inspect persisted logs/tool activity for a swarm or individual worker."""
    if not store.get_swarm(swarm_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Swarm '{swarm_id}' not found.")
    logs = store.get_swarm_logs(swarm_id, member_name=member, limit=limit)
    return {"swarm_id": swarm_id, "member": member, "logs": logs}


@router.post("/{swarm_id}/stop")
async def stop_swarm(
    swarm_id: str,
    session_manager: SessionManager = Depends(get_session_manager),
):
    """Cancel an active swarm execution."""
    stopped = session_manager.trigger_cancel(swarm_id)
    return {"status": "stopped" if stopped else "not_active", "swarm_id": swarm_id}
