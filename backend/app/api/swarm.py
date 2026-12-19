"""API endpoints for LocalForge-AI 3.0 multi-agent /swarm orchestration, board, and logs."""
from __future__ import annotations

import io
import json
import logging
import re
import uuid
import zipfile
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config.settings import Settings, get_settings
from app.database.sqlite_store import SQLiteStore, get_sqlite_store
from app.llm.ollama_client import OllamaClient, get_ollama_client
from app.llm.router import LLMRouter
from app.memory.project_memory import MemoryService, get_memory_service
from app.memory.session_manager import SessionManager, get_session_manager
from app.security.approval_manager import ApprovalManager, get_approval_manager
from app.swarm import SwarmBoard, SwarmCoordinator, get_swarm_board
from app.swarm.log_filter import LogFilterMode, filter_swarm_logs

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
    max_steps_per_worker: int | None = Field(None, ge=4, le=80)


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
    memory_service: MemoryService = Depends(get_memory_service),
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
        memory_service=memory_service,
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


def _safe_filename_part(value: str, fallback: str = "item") -> str:
    """Sanitize an identifier for safe inclusion in archive paths and Content-Disposition filenames."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", (value or "").strip()).strip("._")
    return cleaned or fallback


def _group_logs_by_member(
    members: list[dict[str, Any]],
    logs: list[dict[str, Any]],
    member_filter: str | None,
) -> dict[str, list[dict[str, Any]]]:
    """Group chronological log rows by member name, preserving roster members with zero logs."""
    if member_filter is not None:
        return {member_filter: list(logs)}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for m in members:
        name = str(m.get("name") or "").strip()
        if name:
            grouped.setdefault(name, [])
    for entry in logs:
        name = str(entry.get("member_name") or "unknown")
        grouped.setdefault(name, []).append(entry)
    return grouped


def _fenced_block(lang: str, text: str, indent: str = "") -> list[str]:
    """Render a fenced code block using a fence long enough not to collide with content."""
    fence = "````" if "```" in text else "```"
    lines = [f"{indent}{fence}{lang}"]
    lines.extend(f"{indent}{line}" for line in text.splitlines() or [""])
    lines.append(f"{indent}{fence}")
    return lines


def _format_log_entry_markdown(entry: dict[str, Any], *, include_member: bool = True) -> list[str]:
    """Format a single swarm_logs row into readable Markdown lines."""
    event_type = str(entry.get("event_type") or "event")
    payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
    step = payload.get("step", payload.get("iteration"))
    member_part = f" · `{entry.get('member_name', 'unknown')}`" if include_member else ""
    step_part = f" · step `{step}`" if step is not None else ""
    header = f"- **#{entry.get('id', '?')}** `{entry.get('created_at', '')}`{member_part} · **{event_type}**{step_part}"
    lines = [header]

    if event_type == "tool_call":
        lines.append(f"  - Tool: `{payload.get('tool', 'unknown')}`")
        args = payload.get("arguments")
        if args:
            lines.extend(_fenced_block("json", json.dumps(args, indent=2, ensure_ascii=False), indent="  "))
    elif event_type == "tool_result":
        status_label = "OK" if payload.get("success") else "FAILED"
        lines.append(f"  - Tool: `{payload.get('tool', 'unknown')}` — **{status_label}**")
        output = str(payload.get("output") or "").strip()
        if output:
            lines.extend(_fenced_block("text", output, indent="  "))
    elif event_type == "thinking":
        thought = str(payload.get("text") or payload.get("thought") or "").strip()
        if thought:
            lines.extend(_fenced_block("text", thought, indent="  "))
    elif event_type == "swarm_board":
        seq = payload.get("seq", "?")
        sender = payload.get("sender", entry.get("member_name", "unknown"))
        content = str(payload.get("content") or "").strip()
        lines.append(f"  - Board #{seq} (`@{sender}`): {content}")
    elif event_type in {"loop_abort", "budget_extension"}:
        text = str(payload.get("text") or "").strip()
        if text:
            lines.append(f"  - {text}")
    elif payload:
        lines.extend(_fenced_block("json", json.dumps(payload, indent=2, ensure_ascii=False), indent="  "))

    return lines


def _render_board_markdown(
    swarm: dict[str, Any],
    board_messages: list[dict[str, Any]],
    *,
    heading: str = "## Board Transcript",
) -> list[str]:
    """Render the shared swarm board messages in chronological order."""
    lines = [heading, ""]
    if not board_messages:
        lines.append("_No board messages recorded._")
        return lines

    for msg in board_messages:
        seq = msg.get("seq", "?")
        sender = msg.get("sender", "unknown")
        created_at = msg.get("created_at", "")
        done_badge = " `[done]`" if msg.get("is_done") else ""
        lines.append(f"### #{seq} — @{sender}{done_badge} (`{created_at}`)")
        meta: list[str] = []
        mentions = msg.get("mentions") or []
        if mentions:
            meta.append("Mentions: " + ", ".join(f"`@{m}`" for m in mentions))
        if msg.get("reply_to_seq") is not None:
            meta.append(f"Reply to: `#{msg['reply_to_seq']}`")
        if meta:
            lines.append(" | ".join(meta))
        lines.append("")
        lines.append(str(msg.get("content") or ""))
        lines.append("")
    return lines


def _render_roster_markdown(members: list[dict[str, Any]]) -> list[str]:
    """Render the swarm member roster and aggregated token/cost table."""
    lines = ["## Member Roster & Usage", ""]
    if not members:
        lines.append("_No members registered._")
        return lines

    lines.extend([
        "| Member | Role | Model | Provider | Status | Workspace | Tokens In | Tokens Out | Cost (USD) |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |",
    ])
    total_in = 0
    total_out = 0
    total_cost = 0.0
    for m in members:
        t_in = int(m.get("tokens_in") or 0)
        t_out = int(m.get("tokens_out") or 0)
        cost = float(m.get("cost_usd") or 0.0)
        total_in += t_in
        total_out += t_out
        total_cost += cost
        lines.append(
            f"| `{m.get('name', '')}` | {m.get('role', '')} | `{m.get('model', '')}` | "
            f"`{m.get('provider', '')}` | `{m.get('status', '')}` | `{m.get('workspace_mode', '')}` | "
            f"{t_in:,} | {t_out:,} | ${cost:.6f} |"
        )
    lines.append(f"| **Total** | | | | | | **{total_in:,}** | **{total_out:,}** | **${total_cost:.6f}** |")
    return lines


def _render_single_markdown(
    *,
    exported_at: str,
    swarm: dict[str, Any],
    members: list[dict[str, Any]],
    board_messages: list[dict[str, Any]],
    logs: list[dict[str, Any]],
    logs_by_member: dict[str, list[dict[str, Any]]],
    member_filter: str | None,
    effective_filter: LogFilterMode = "raw",
    filter_stats: dict[str, int] | None = None,
) -> str:
    """Build the complete single-file Markdown export report for a swarm."""
    title = str(swarm.get("title") or swarm.get("swarm_id") or "Swarm")
    lines = [
        f"# Swarm Export: {title}",
        "",
        "## Swarm Overview",
        "",
        f"- **Swarm ID:** `{swarm.get('swarm_id', '')}`",
        f"- **Session ID:** `{swarm.get('session_id', '')}`",
        f"- **Status:** `{swarm.get('status', '')}`",
        f"- **Coordinator Model:** `{swarm.get('coordinator_model', '')}`",
        f"- **Workspace Root:** `{swarm.get('workspace_root', '')}`",
        f"- **Created At:** `{swarm.get('created_at', '')}`",
        f"- **Updated At:** `{swarm.get('updated_at', '')}`",
        f"- **Exported At:** `{exported_at}`",
    ]
    if member_filter is not None:
        lines.append(f"- **Member Filter:** `{member_filter}`")
    if effective_filter == "important" and filter_stats is not None:
        lines.append(
            f"- **Filter:** important (kept {filter_stats['kept_logs']} of {filter_stats['total_logs']} log events)"
        )
    lines.extend([
        "",
        "### Goal",
        "",
        str(swarm.get("goal") or ""),
    ])
    steps = swarm.get("steps") or []
    if steps:
        lines.extend(["", "### Steps", ""])
        for st in steps:
            st_status = str(st.get("status") or "pending")
            mark = "x" if st_status == "done" else ("~" if st_status == "in_progress" else " ")
            lines.append(f"- [{mark}] {st.get('title', '')} (`{st_status}`)")

    lines.extend(["", *_render_roster_markdown(members), "", *_render_board_markdown(swarm, board_messages)])

    lines.extend(["", "## Chronological Tool & Thinking Logs", "", f"Total log events: **{len(logs)}**", ""])
    if not logs:
        lines.append("_No log events recorded._")
    else:
        for entry in logs:
            lines.extend(_format_log_entry_markdown(entry, include_member=True))

    lines.extend(["", "## Logs by Member", ""])
    if not logs_by_member:
        lines.append("_No member logs recorded._")
    else:
        for m_name, m_logs in logs_by_member.items():
            lines.extend([f"### {m_name} ({len(m_logs)} event(s))", ""])
            if not m_logs:
                lines.append("_No log events recorded for this member._")
            else:
                for entry in m_logs:
                    lines.extend(_format_log_entry_markdown(entry, include_member=False))
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _render_member_markdown(
    swarm_id: str,
    member_name: str,
    member_info: dict[str, Any] | None,
    member_logs: list[dict[str, Any]],
    exported_at: str,
) -> str:
    """Render a single member's profile and chronological activity logs as Markdown."""
    lines = [
        f"# Member Logs: {member_name}",
        "",
        f"- **Swarm ID:** `{swarm_id}`",
        f"- **Exported At:** `{exported_at}`",
        f"- **Log Events:** {len(member_logs)}",
    ]
    if member_info:
        lines.extend([
            f"- **Role:** {member_info.get('role', '')}",
            f"- **Model:** `{member_info.get('provider', '')}:{member_info.get('model', '')}`",
            f"- **Status:** `{member_info.get('status', '')}`",
            f"- **Workspace Mode:** `{member_info.get('workspace_mode', '')}`",
            f"- **Usage:** {int(member_info.get('tokens_in') or 0):,} in / "
            f"{int(member_info.get('tokens_out') or 0):,} out (${float(member_info.get('cost_usd') or 0.0):.6f})",
        ])
        if member_info.get("brief"):
            lines.extend(["", "## Brief", "", str(member_info["brief"])])

    lines.extend(["", "## Activity Logs", ""])
    if not member_logs:
        lines.append("_No log events recorded for this member._")
    else:
        for entry in member_logs:
            lines.extend(_format_log_entry_markdown(entry, include_member=False))

    return "\n".join(lines).rstrip() + "\n"


def _build_split_zip(
    *,
    exported_at: str,
    swarm: dict[str, Any],
    members: list[dict[str, Any]],
    board_messages: list[dict[str, Any]],
    logs_by_member: dict[str, list[dict[str, Any]]],
    member_filter: str | None,
    requested_format: str,
    effective_filter: LogFilterMode = "raw",
    filter_stats: dict[str, int] | None = None,
) -> bytes:
    """Build an in-memory ZIP archive containing split JSON, Markdown, and manifest files."""
    swarm_id = str(swarm.get("swarm_id") or "")
    member_lookup = {str(m.get("name") or ""): m for m in members if m.get("name")}
    buf = io.BytesIO()
    manifest_entries: list[str] = []

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        swarm_doc: dict[str, Any] = {
            "exported_at": exported_at,
            "swarm": swarm,
            "steps": swarm.get("steps") or [],
            "members": members,
        }
        if effective_filter == "important" and filter_stats is not None:
            swarm_doc["filter"] = "important"
            swarm_doc["filter_stats"] = filter_stats
        zf.writestr("swarm.json", json.dumps(swarm_doc, indent=2, ensure_ascii=False))
        manifest_entries.append("swarm.json - Swarm metadata, steps, and member roster")

        board_doc = {
            "exported_at": exported_at,
            "swarm_id": swarm_id,
            "message_count": len(board_messages),
            "messages": board_messages,
        }
        zf.writestr("board.json", json.dumps(board_doc, indent=2, ensure_ascii=False))
        manifest_entries.append(f"board.json - Full message board ({len(board_messages)} message(s))")

        board_md_lines = [
            f"# Board Transcript: {swarm.get('title') or swarm_id}",
            "",
            f"- **Swarm ID:** `{swarm_id}`",
            f"- **Exported At:** `{exported_at}`",
            f"- **Messages:** {len(board_messages)}",
            "",
            *_render_board_markdown(swarm, board_messages, heading="## Messages"),
        ]
        zf.writestr("board.md", "\n".join(board_md_lines).rstrip() + "\n")
        manifest_entries.append("board.md - Human-readable full board transcript")

        used_member_stems: set[str] = set()
        for m_name, m_logs in logs_by_member.items():
            base_stem = _safe_filename_part(m_name, fallback="member")
            stem = base_stem
            suffix = 2
            while stem in used_member_stems:
                stem = f"{base_stem}_{suffix}"
                suffix += 1
            used_member_stems.add(stem)

            m_info = member_lookup.get(m_name)
            json_path = f"members/{stem}.json"
            md_path = f"members/{stem}.md"

            member_doc: dict[str, Any] = {
                "exported_at": exported_at,
                "swarm_id": swarm_id,
                "member": m_name,
                "profile": m_info,
                "log_count": len(m_logs),
                "logs": m_logs,
            }
            if effective_filter == "important":
                member_doc["filter"] = "important"
            zf.writestr(json_path, json.dumps(member_doc, indent=2, ensure_ascii=False))
            zf.writestr(md_path, _render_member_markdown(swarm_id, m_name, m_info, m_logs, exported_at))
            manifest_entries.append(f"{json_path} - Logs JSON for {m_name} ({len(m_logs)} event(s))")
            manifest_entries.append(f"{md_path} - Logs Markdown for {m_name} ({len(m_logs)} event(s))")

        readme_lines = [
            "LocalForge-AI Swarm Log Export (Split Archive)",
            "================================================",
            f"Swarm ID:   {swarm_id}",
            f"Title:      {swarm.get('title', '')}",
            f"Status:     {swarm.get('status', '')}",
            f"Exported:   {exported_at}",
            f"Format opt: {requested_format}",
            f"Member opt: {member_filter or '(all)'}",
        ]
        if effective_filter == "important" and filter_stats is not None:
            readme_lines.append(
                f"Filter opt: important (kept {filter_stats['kept_logs']} of "
                f"{filter_stats['total_logs']} log events; excluded {filter_stats['excluded_logs']})"
            )
        readme_lines.extend([
            "",
            "Included files:",
            *[f"  - {item}" for item in manifest_entries],
            "  - README.txt - This archive manifest",
            "",
        ])
        zf.writestr("README.txt", "\n".join(readme_lines))

    return buf.getvalue()


@router.get("/{swarm_id}/logs/export")
async def export_swarm_logs(
    swarm_id: str,
    mode: Literal["single", "split"] = Query("single"),
    format: Literal["json", "markdown"] = Query("json"),
    member: str | None = Query(None),
    filter: Literal["raw", "important"] = Query(
        "raw",
        description="Export full raw logs or important high-signal events only",
    ),
    important_only: bool = Query(
        False,
        description="Convenience boolean alias; when true overrides filter to 'important'",
    ),
    store: SQLiteStore = Depends(get_sqlite_store),
):
    """Export swarm logs (raw or important-only), board transcript, and metadata as JSON, Markdown, or split ZIP."""
    swarm = store.get_swarm(swarm_id)
    if not swarm:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Swarm '{swarm_id}' not found.")

    effective_filter: LogFilterMode = "important" if important_only else filter
    exported_at = datetime.now(UTC).isoformat()
    members = store.get_swarm_members(swarm_id)
    board_messages = store.read_swarm_board(swarm_id, since_seq=0, limit=None)
    raw_logs = store.get_swarm_logs(swarm_id, member_name=member, limit=None)
    logs, filter_stats = filter_swarm_logs(raw_logs, mode=effective_filter)
    logs_by_member = _group_logs_by_member(members, logs, member)
    safe_id = _safe_filename_part(swarm_id, fallback="swarm")
    file_tag = "important_logs" if effective_filter == "important" else "logs"

    if mode == "split":
        zip_bytes = _build_split_zip(
            exported_at=exported_at,
            swarm=swarm,
            members=members,
            board_messages=board_messages,
            logs_by_member=logs_by_member,
            member_filter=member,
            requested_format=format,
            effective_filter=effective_filter,
            filter_stats=filter_stats,
        )
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="swarm_{safe_id}_{file_tag}.zip"'},
        )

    if format == "markdown":
        md_report = _render_single_markdown(
            exported_at=exported_at,
            swarm=swarm,
            members=members,
            board_messages=board_messages,
            logs=logs,
            logs_by_member=logs_by_member,
            member_filter=member,
            effective_filter=effective_filter,
            filter_stats=filter_stats,
        )
        return Response(
            content=md_report,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="swarm_{safe_id}_{file_tag}.md"'},
        )

    payload: dict[str, Any] = {
        "exported_at": exported_at,
        "swarm": swarm,
        "members": members,
        "board": board_messages,
        "logs": logs,
        "logs_by_member": logs_by_member,
    }
    if effective_filter == "important":
        payload["filter"] = "important"
        payload["filter_stats"] = filter_stats
    if member is not None:
        payload["member"] = member
    return Response(
        content=json.dumps(payload, indent=2, ensure_ascii=False),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="swarm_{safe_id}_{file_tag}.json"'},
    )


@router.post("/{swarm_id}/stop")
async def stop_swarm(
    swarm_id: str,
    session_manager: SessionManager = Depends(get_session_manager),
):
    """Cancel an active swarm execution."""
    stopped = session_manager.trigger_cancel(swarm_id)
    return {"status": "stopped" if stopped else "not_active", "swarm_id": swarm_id}
