"""Endpoints for inspecting and clearing Conversation, Task, Project, and Episodic memory, plus system telemetry."""
from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from app.config.settings import Settings, get_settings
from app.config.telemetry import get_memory_stats
from app.memory.project_memory import (
    MemoryService,
    get_memory_service,
    normalize_workspace_root,
)
from app.memory.session_manager import SessionManager, get_session_manager

router = APIRouter(prefix="/api/memory", tags=["Memory"])


class ProjectNoteRequest(BaseModel):
    """Payload to store a project convention or architectural decision."""
    category: str = Field(..., description="'convention' or 'decision'")
    text: str = Field(..., min_length=1)
    workspace_root: str | None = Field(None, description="Optional workspace root override")


class EpisodicMemoryRequest(BaseModel):
    """Payload to store or update a workspace episodic memory entry."""
    workspace_root: str | None = Field(None, description="Workspace root (defaults to active workspace)")
    kind: str = Field(
        "convention",
        description="Episode kind: verified_command, error_fix, file_hotspot, convention, or swarm_outcome",
    )
    title: str = Field(..., min_length=1)
    detail: str = Field(..., min_length=1)
    tags: list[str] = Field(default_factory=list)
    file_paths: list[str] = Field(default_factory=list)
    source_swarm_id: str | None = None
    confidence: float = Field(1.0, ge=0.0, le=1.0)


def _resolve_workspace(settings: Settings, workspace_root: str | None) -> str:
    raw = workspace_root if workspace_root and workspace_root.strip() else str(settings.get_effective_workspace())
    return normalize_workspace_root(raw)


@router.get("/sessions")
async def list_persisted_sessions(
    session_manager: SessionManager = Depends(get_session_manager),
):
    """List all persisted conversation sessions."""
    return {"sessions": session_manager.list_sessions()}


@router.get("/tasks")
async def list_session_tasks(
    session_id: str = Query("default", description="Session identifier"),
    workspace_root: str | None = Query(None, description="Optional workspace root filter"),
    limit: int = Query(20, ge=1, le=200),
    memory_service: MemoryService = Depends(get_memory_service),
):
    """List persisted Level 2 Task Memory records for a session or workspace."""
    if workspace_root and workspace_root.strip():
        ws = normalize_workspace_root(workspace_root)
        return {"workspace_root": ws, "tasks": memory_service.get_workspace_tasks(ws, limit=limit)}
    return {"session_id": session_id, "tasks": memory_service.get_session_tasks(session_id)}


@router.delete("/tasks")
async def clear_workspace_tasks(
    workspace_root: str | None = Query(None, description="Workspace root to clear, or '*' with all=true"),
    all_workspaces: bool = Query(False, alias="all", description="Clear tasks across all workspaces"),
    settings: Settings = Depends(get_settings),
    memory_service: MemoryService = Depends(get_memory_service),
):
    """Clear persisted Level 2 Task Memory for the active/specified workspace or all workspaces."""
    if all_workspaces or (workspace_root and workspace_root.strip() == "*"):
        deleted = memory_service.clear_workspace_tasks(None)
        return {"status": "cleared", "workspace_root": "*", "deleted": deleted}
    ws = _resolve_workspace(settings, workspace_root)
    deleted = memory_service.clear_workspace_tasks(ws)
    return {"status": "cleared", "workspace_root": ws, "deleted": deleted}


@router.get("/project")
async def get_project_memory(
    workspace_root: str | None = Query(None, description="Optional workspace root override"),
    settings: Settings = Depends(get_settings),
    memory_service: MemoryService = Depends(get_memory_service),
):
    """Retrieve persisted Level 3 Project Memory for the active workspace."""
    workspace = _resolve_workspace(settings, workspace_root)
    mem = memory_service.get_project_memory(workspace)
    return {"workspace_root": workspace, "project_memory": mem}


@router.post("/project/note")
async def add_project_note(
    payload: ProjectNoteRequest,
    settings: Settings = Depends(get_settings),
    memory_service: MemoryService = Depends(get_memory_service),
):
    """Record a project convention or architectural decision in Project Memory."""
    workspace = _resolve_workspace(settings, payload.workspace_root)
    if payload.category == "convention":
        memory_service.add_project_convention(workspace, payload.text.strip())
    else:
        memory_service.add_architectural_decision(workspace, payload.text.strip())
    return {"status": "saved", "workspace_root": workspace}


@router.get("/episodic")
async def list_episodic_memory(
    workspace_root: str | None = Query(None, description="Workspace root (defaults to active workspace)"),
    query: str = Query("", description="Optional relevance query to rank episodic entries"),
    kind: str | None = Query(None, description="Optional episode kind filter"),
    limit: int = Query(20, ge=1, le=200),
    settings: Settings = Depends(get_settings),
    memory_service: MemoryService = Depends(get_memory_service),
):
    """List or relevance-rank persisted Level 4 Episodic Memory for a workspace."""
    workspace = _resolve_workspace(settings, workspace_root)
    if query.strip():
        ranked = memory_service.query_relevant_memory(workspace, query=query.strip(), limit=max(limit * 3, 50))
        episodic_ranked = [
            item for item in ranked
            if item.get("source") == "episodic_memory" and (not kind or item.get("kind") == kind)
        ][:limit]
        return {
            "workspace_root": workspace,
            "query": query.strip(),
            "episodes": episodic_ranked,
            "count": len(episodic_ranked),
        }
    episodes = memory_service.get_episodes(workspace_root=workspace, kind=kind, limit=limit)
    return {
        "workspace_root": workspace,
        "query": "",
        "episodes": episodes,
        "count": len(episodes),
    }


@router.post("/episodic")
async def record_episodic_memory(
    payload: EpisodicMemoryRequest,
    settings: Settings = Depends(get_settings),
    memory_service: MemoryService = Depends(get_memory_service),
):
    """Create or deduplicate-update an episodic memory lesson for a workspace."""
    workspace = _resolve_workspace(settings, payload.workspace_root)
    episode = memory_service.record_episode(
        workspace_root=workspace,
        kind=payload.kind,
        title=payload.title,
        detail=payload.detail,
        tags=payload.tags,
        file_paths=payload.file_paths,
        source_swarm_id=payload.source_swarm_id,
        confidence=payload.confidence,
    )
    return {"status": "saved", "workspace_root": workspace, "episode": episode}


@router.delete("/episodic")
async def clear_episodic_memory(
    workspace_root: str | None = Query(None, description="Workspace root to clear, or '*' with all=true"),
    episode_id: str | None = Query(None, description="Specific episode ID to delete"),
    all_workspaces: bool = Query(False, alias="all", description="Clear episodes across all workspaces"),
    settings: Settings = Depends(get_settings),
    memory_service: MemoryService = Depends(get_memory_service),
):
    """Clear persisted Level 4 Episodic Memory for a workspace, episode ID, or all workspaces."""
    if episode_id:
        deleted = memory_service.delete_episodes(episode_id=episode_id)
        return {"status": "cleared", "episode_id": episode_id, "deleted": deleted}
    if all_workspaces or (workspace_root and workspace_root.strip() == "*"):
        deleted = memory_service.delete_episodes(workspace_root=None)
        return {"status": "cleared", "workspace_root": "*", "deleted": deleted}
    workspace = _resolve_workspace(settings, workspace_root)
    deleted = memory_service.delete_episodes(workspace_root=workspace)
    return {"status": "cleared", "workspace_root": workspace, "deleted": deleted}


@router.delete("/conversations")
async def clear_conversations(
    session_id: str | None = Query(None, description="Specific session to clear, or omit to clear all"),
    session_manager: SessionManager = Depends(get_session_manager),
):
    """Clear conversation memory (Level 1)."""
    if session_id:
        cleared = session_manager.clear_session(session_id)
        return {"status": "cleared", "scope": session_id, "cleared": cleared}
    session_manager.clear_all_conversations()
    return {"status": "cleared", "scope": "all"}


@router.delete("/project")
async def clear_project_memory(
    workspace_root: str | None = Query(None, description="Optional workspace root override"),
    settings: Settings = Depends(get_settings),
    memory_service: MemoryService = Depends(get_memory_service),
):
    """Clear persisted Level 3 Project Memory for the active workspace."""
    workspace = _resolve_workspace(settings, workspace_root)
    memory_service.clear_project_memory(workspace)
    return {"status": "cleared", "workspace_root": workspace}


@router.get("/telemetry")
async def get_backend_telemetry():
    """Return process memory footprint and host RAM availability."""
    return get_memory_stats()
