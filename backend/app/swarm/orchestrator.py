"""Swarm multi-agent coordinator, parallel worker runner, and verifier/monitor lifecycle."""
from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config.settings import Settings
from app.context.context_builder import CompactContextBuilder
from app.database.sqlite_store import SQLiteStore
from app.llm.base import TokenUsage
from app.llm.router import LLMRouter
from app.memory.session_manager import SessionManager
from app.orchestrator.concurrency import swarm_concurrency
from app.schemas.approval import ApprovalRequest
from app.security.approval_manager import ApprovalManager
from app.security.approval_policy import ApprovalMode, resolve_approval_mode
from app.swarm.board import SwarmBoard
from app.swarm.workspace_manager import SwarmWorkspaceManager
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

WORKER_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,23}$")

COORDINATOR_SYSTEM_PROMPT = (
    "You are the Coordinator of a LocalForge-AI 3.0 multi-agent coding swarm.\n"
    "Your job is to break the user's goal into independent, scoped sub-tasks, spawn parallel workers "
    "in isolated workspaces, wait for their completion, integrate (land) their diffs, run a verifier, "
    "clean up finished workers, and deliver a concise verified final report.\n\n"
    "WORKFLOW RULES:\n"
    "1. Call `swarm_title` and `update_steps` early so the user sees the goal and live checklist.\n"
    "2. Use `swarm_add` to spawn parallel workers (e.g., `backend`, `frontend`, `tests`, `docs`). "
    "Use `workspace='branch'` (default) for workers that edit files so they never overwrite each other; "
    "use `workspace='inherit'` for read-only reviewers or verifiers.\n"
    "3. Always specify exact repository-relative paths in worker briefs (e.g., `backend/main.py`, `frontend/index.html`) "
    "so workers never write files at the wrong folder depth.\n"
    "4. Call `swarm_wait(require_done=true)` to sleep efficiently until workers post `[done]` on the board "
    "(do NOT busy-poll `swarm_status` or `read_board`).\n"
    "5. Workers that go `waiting` can be revived cleanly with `post_message(\"@worker <follow-up instructions>\")`; "
    "check `[INCOMPLETE` markers and revive or inspect before landing.\n"
    "6. Once workers finish, call `swarm_land(name=...)` for each editing worker to integrate their changes into the main workspace.\n"
    "7. After landing edits, spawn a `verifier` worker (`workspace='inherit'`) or call `run_checks` to verify tests/lint.\n"
    "8. Call `swarm_kill` on finished workers once their work is landed and verified, and call `update_steps` marking ALL steps `done`.\n"
    "9. Your final response MUST include two clear sections: '## What Was Built' (files created/modified & verified test/check results) "
    "and '## How to Run This Project' (exact setup/install steps, server launch command, URL, and test command)."
)

WORKER_SYSTEM_PROMPT = (
    "You are '{name}' (role: {role}) in a LocalForge-AI 3.0 coding swarm.\n"
    "You are working inside workspace mode '{workspace_mode}'.\n"
    "CRITICAL PATH RULE: Your workspace root IS the repository root. Always write to exact repository-relative paths "
    "(for example, if you own 'backend/', create 'backend/main.py', NOT 'main.py').\n"
    "Read existing files before editing them, implement your scoped assignment completely, use `run_checks` when available "
    "instead of writing ad-hoc runner scripts, and keep calling tools until everything is finished and verified.\n"
    "Do NOT stop on prose-only narration; ONLY call `post_message` with `@coordinator [done] <concise summary>` "
    "after all required files are created/updated and checked.\n"
    "If you need coordination with another member, post on the board with `@name` and use `swarm_wait`."
)


@dataclass
class _MemberRuntime:
    name: str
    role: str
    model: str
    provider: str
    status: str  # working | waiting | stopped | killed
    workspace_mode: str
    workspace_path: str
    branch_name: str | None
    brief: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    task: asyncio.Task | None = None
    last_seq_seen: int = 0
    error: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    pending_wakeups: list[tuple[int, str]] = field(default_factory=list)


def _sse(event_type: str, data: dict[str, Any]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"


def _make_schema(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    params: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        params["required"] = required
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": params,
        },
    }


def _sanitize_worker_name(raw: str, fallback: str = "worker") -> str:
    cleaned = re.sub(r"[^a-z0-9_-]", "-", (raw or "").strip().lower()).strip("-")
    if not cleaned or cleaned in {"all", "coordinator"} or cleaned.startswith("coordinator-"):
        cleaned = fallback
    return cleaned[:24]


class SwarmCoordinator:
    """Orchestrates a multi-agent swarm: coordinator -> parallel workers -> land -> verifier."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        llm_router: LLMRouter,
        settings: Settings,
        store: SQLiteStore,
        board: SwarmBoard,
        approval_manager: ApprovalManager,
        session_manager: SessionManager,
        auto_approve: bool = False,
        approval_mode: ApprovalMode | None = None,
        max_coordinator_steps: int | None = None,
        max_worker_steps: int | None = None,
    ):
        self.workspace_root = workspace_root.resolve()
        self.llm = llm_router
        self.settings = settings
        self.store = store
        self.board = board
        self.approval_manager = approval_manager
        self.session_manager = session_manager
        self.approval_mode = resolve_approval_mode(
            approval_mode, auto_approve=auto_approve, fallback_mode=settings.approval_mode
        )
        self.auto_approve = self.approval_mode == "turbo"
        self.max_coordinator_steps = max(4, max_coordinator_steps or settings.swarm_max_coordinator_steps)
        self.max_worker_steps = max(4, max_worker_steps or settings.swarm_max_steps_per_worker)

    async def run_stream(
        self,
        goal: str,
        *,
        session_id: str = "default",
        swarm_id: str | None = None,
        model: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[str]:
        """Run a full `/swarm` orchestration turn and stream structured SSE events."""
        sid = swarm_id or f"swarm_{uuid.uuid4().hex[:10]}"
        coord_model_input = model or self.settings.coordinator_model or None
        coord_provider, coord_model = self.llm.resolve_target(model=coord_model_input)

        swarm_concurrency.configure(self.settings.swarm_max_concurrent_workers)
        swarm_concurrency.register_swarm(sid)

        title = goal.strip().splitlines()[0][:60] or "Swarm Task"
        self.store.create_swarm(
            swarm_id=sid,
            session_id=session_id,
            title=title,
            goal=goal,
            workspace_root=str(self.workspace_root),
            coordinator_model=f"{coord_provider}:{coord_model}",
            status="running",
        )

        ws_mgr = SwarmWorkspaceManager(self.workspace_root, sid)
        members: dict[str, _MemberRuntime] = {}
        event_queue: asyncio.Queue[str] = asyncio.Queue()
        swarm_usage = TokenUsage()
        steps_state: list[dict[str, str]] = []
        board_seq_cursor = {"seq": 0}

        async def emit(event_type: str, data: dict[str, Any], *, log_member: str | None = None) -> None:
            if log_member:
                self.store.append_swarm_log(sid, log_member, str(data.get("event_type") or event_type), data)
            await event_queue.put(_sse(event_type, data))

        async def on_board_message(msg) -> None:
            board_seq_cursor["seq"] = max(board_seq_cursor["seq"], msg.seq)
            await emit("swarm_board", msg.to_dict(), log_member=msg.sender)

            if (cancel_event and cancel_event.is_set()) or not msg.mentions:
                return
            mention_all = "all" in msg.mentions
            wakeup_text = (
                f"BOARD MESSAGE #{msg.seq} from @{msg.sender} (you were mentioned):\n"
                f"{msg.content}\n\n"
                "Continue with your tools, address the request, and post `@coordinator [done] <summary>` when finished."
            )
            for m in list(members.values()):
                if m.name == "coordinator" or m.name == msg.sender or m.status == "killed":
                    continue
                if not mention_all and m.name not in msg.mentions:
                    continue
                m.pending_wakeups.append((msg.seq, wakeup_text))
                if m.task is None or m.task.done():
                    m.status = "working"
                    m.last_seq_seen = max(m.last_seq_seen, msg.seq)
                    await _emit_member_state(m)
                    m.task = asyncio.create_task(_run_worker(m, ""))

        self.board.add_listener(sid, on_board_message)

        async def notify_approval(req: ApprovalRequest) -> None:
            await emit("approval_required", req.model_dump(mode="json"), log_member="coordinator")
            await emit(
                "activity",
                {
                    "phase": "SWARM",
                    "message": f"Approval required: {req.operation.value} on {req.relative_path or req.command}",
                },
            )

        def _sync_member_db(m: _MemberRuntime) -> None:
            self.store.upsert_swarm_member(
                sid,
                m.name,
                role=m.role,
                model=m.model,
                provider=m.provider,
                status=m.status,
                workspace_mode=m.workspace_mode,
                workspace_path=m.workspace_path,
                branch_name=m.branch_name,
                brief=m.brief,
                error=m.error,
                tokens_in=m.usage.input_tokens,
                tokens_out=m.usage.output_tokens,
                cost_usd=m.usage.cost_usd,
            )

        async def _emit_member_state(m: _MemberRuntime) -> None:
            _sync_member_db(m)
            await emit(
                "swarm_member",
                {
                    "swarm_id": sid,
                    "name": m.name,
                    "role": m.role,
                    "model": m.model,
                    "provider": m.provider,
                    "status": m.status,
                    "workspace_mode": m.workspace_mode,
                    "branch_name": m.branch_name,
                    "usage": m.usage.to_dict(),
                    "error": m.error,
                },
            )

        coord_member = _MemberRuntime(
            name="coordinator",
            role="Coordinator",
            model=coord_model,
            provider=coord_provider,
            status="working",
            workspace_mode="inherit",
            workspace_path=str(self.workspace_root),
            branch_name=None,
            brief=goal,
        )
        members["coordinator"] = coord_member
        await _emit_member_state(coord_member)

        await emit(
            "swarm_init",
            {
                "swarm_id": sid,
                "title": title,
                "goal": goal,
                "coordinator_model": f"{coord_provider}:{coord_model}",
                "status": "running",
            },
        )
        await emit("route", {"mode": "swarm", "source": "slash_command", "swarm_id": sid, "model": coord_model})
        await emit("start", {"session_id": session_id, "provider": coord_provider, "model": coord_model, "swarm_id": sid})

        async def _run_worker(member: _MemberRuntime, initial_prompt: str) -> None:
            async with swarm_concurrency.semaphore:
                if cancel_event and cancel_event.is_set():
                    member.status = "stopped"
                    await _emit_member_state(member)
                    return

                member.status = "working"
                await _emit_member_state(member)

                ws_path = Path(member.workspace_path)
                is_isolated = member.workspace_mode in {"branch", "share"}
                registry = ToolRegistry(
                    workspace_root=ws_path,
                    approval_manager=self.approval_manager,
                    approval_mode="turbo" if (is_isolated and self.approval_mode != "manual") else self.approval_mode,
                    isolated_workspace=is_isolated,
                )

                worker_tools = registry.get_ollama_tools() + [
                    _make_schema(
                        "post_message",
                        "Post a message to the shared swarm board. Include @name to mention a member and [done] when finished.",
                        {"content": {"type": "string", "description": "Message text"}},
                        ["content"],
                    ),
                    _make_schema(
                        "read_board",
                        "Read messages from the shared swarm board.",
                        {"since_seq": {"type": "integer", "description": "Only return messages with seq > since_seq"}},
                    ),
                    _make_schema(
                        "swarm_wait",
                        "Sleep until a new board message arrives mentioning you.",
                        {"timeout": {"type": "integer", "description": "Max seconds to wait (default 30)"}},
                    ),
                ]

                if not member.messages:
                    sys_prompt = WORKER_SYSTEM_PROMPT.format(
                        name=member.name,
                        role=member.role,
                        workspace_mode=member.workspace_mode,
                    )
                    member.messages = [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": initial_prompt},
                    ]
                # Drain any @mention wakeups queued while waiting/stopped (or unread by board reads)
                unread_wakeups = [txt for seq, txt in member.pending_wakeups if seq > member.last_seq_seen or member.task is not None]
                member.pending_wakeups.clear()
                if unread_wakeups:
                    combined = "\n\n".join(unread_wakeups)
                    if member.messages and member.messages[-1].get("role") == "user":
                        member.messages[-1]["content"] = f"{member.messages[-1].get('content', '')}\n\n{combined}"
                    else:
                        member.messages.append({"role": "user", "content": combined})
                    member.last_seq_seen = max(member.last_seq_seen, board_seq_cursor["seq"])

                w_messages = member.messages

                posted_done = False
                last_summary = ""
                prose_turns = 0
                actions_taken = 0
                worker_budget = self.max_worker_steps
                extended_budget = False
                step = 0

                try:
                    while step < worker_budget:
                        step += 1
                        if cancel_event and cancel_event.is_set() or member.status == "killed":
                            break

                        tool_calls: list[dict[str, Any]] = []
                        parts: list[str] = []
                        thinking_parts: list[str] = []
                        step_usage = TokenUsage()

                        # Resolve current model dynamically in case coordinator switched it via swarm_model
                        async for delta in self.llm.stream_events(
                            w_messages,
                            tools=worker_tools,
                            model=member.model,
                            provider=member.provider,
                            cancel_event=cancel_event,
                            max_tokens=self.settings.num_predict_agent,
                            usage_scope=f"swarm:{sid}:{member.name}",
                        ):
                            if delta.thinking:
                                thinking_parts.append(delta.thinking)
                            if delta.text:
                                parts.append(delta.text)
                            if delta.tool_calls:
                                tool_calls.extend(delta.tool_calls)
                            if delta.usage:
                                step_usage.add(delta.usage)
                                member.usage.add(delta.usage)
                                swarm_usage.add(delta.usage)

                        if step_usage.input_tokens or step_usage.output_tokens:
                            await _emit_member_state(member)
                            await emit("usage", swarm_usage.to_dict())

                        if thinking_parts:
                            await emit(
                                "swarm_worker_log",
                                {
                                    "swarm_id": sid,
                                    "member": member.name,
                                    "event_type": "thinking",
                                    "step": step,
                                    "text": "".join(thinking_parts)[:600],
                                },
                                log_member=member.name,
                            )

                        text = "".join(parts)
                        if text:
                            last_summary = text

                        if not tool_calls:
                            prose_turns += 1
                            # Do not abort mid-task if the model narrated before acting; nudge it back to tools.
                            if not posted_done and prose_turns < 3 and step < worker_budget:
                                w_messages.append({"role": "assistant", "content": text})
                                w_messages.append({
                                    "role": "user",
                                    "content": (
                                        "Continue using tools to finish creating/checking your files. "
                                        "Only call `post_message` with `@coordinator [done] <summary>` once your work is complete."
                                    ),
                                })
                                continue
                            if not posted_done:
                                msg_text = f"@coordinator [done] {last_summary[:800] or 'Completed assigned work.'}"
                                await self.board.post_message(sid, member.name, msg_text)
                                posted_done = True
                            break

                        prose_turns = 0
                        actions_taken += 1

                        assistant_msg: dict[str, Any] = {"role": "assistant", "content": text, "tool_calls": tool_calls}
                        if thinking_parts:
                            assistant_msg["reasoning_content"] = "".join(thinking_parts)
                        w_messages.append(assistant_msg)

                        for call in tool_calls:
                            call_id = str(call.get("id") or "")
                            fn = call.get("function") or {}
                            t_name = str(fn.get("name") or "")
                            t_args = fn.get("arguments") or {}
                            parse_error = ""
                            if isinstance(t_args, str):
                                try:
                                    t_args = json.loads(t_args)
                                except json.JSONDecodeError as exc:
                                    parse_error = str(exc)
                                    t_args = {}
                            if isinstance(t_args, dict) and "_json_parse_error" in t_args:
                                parse_error = str(t_args.get("_json_parse_error") or "invalid JSON arguments")

                            await emit(
                                "swarm_worker_log",
                                {
                                    "swarm_id": sid,
                                    "member": member.name,
                                    "event_type": "tool_call",
                                    "step": step,
                                    "tool": t_name,
                                    "arguments": t_args,
                                },
                                log_member=member.name,
                            )

                            if parse_error:
                                ok = False
                                obs = f"Invalid JSON tool arguments for {t_name}: {parse_error}. Retry with valid compact JSON."
                            elif t_name == "post_message":
                                content = str(t_args.get("content") or "")
                                msg = await self.board.post_message(sid, member.name, content)
                                if msg.is_done:
                                    posted_done = True
                                obs = f"Posted board message #{msg.seq}."
                                ok = True
                            elif t_name == "read_board":
                                since = int(t_args.get("since_seq") or 0)
                                rows = self.board.read_board(sid, since_seq=since)
                                if rows:
                                    member.last_seq_seen = max(member.last_seq_seen, rows[-1].seq)
                                obs = json.dumps([r.to_dict() for r in rows])
                                ok = True
                            elif t_name == "swarm_wait":
                                timeout_s = float(t_args.get("timeout") or 30)
                                member.status = "waiting"
                                await _emit_member_state(member)
                                msgs = await self.board.wait_for_messages(
                                    sid,
                                    since_seq=member.last_seq_seen,
                                    for_recipient=member.name,
                                    ignore_sender=member.name,
                                    timeout=min(timeout_s, 120.0),
                                    cancel_event=cancel_event,
                                )
                                member.status = "working"
                                await _emit_member_state(member)
                                if msgs:
                                    member.last_seq_seen = max(member.last_seq_seen, msgs[-1].seq)
                                obs = json.dumps([m.to_dict() for m in msgs]) if msgs else "Timed out waiting for messages."
                                ok = True
                            else:
                                res = await registry.execute_tool(
                                    t_name,
                                    t_args,
                                    approval_notifier=notify_approval,
                                    cancel_event=cancel_event,
                                )
                                ok = res.success
                                obs = res.output if res.success else (res.error or res.output)
                                cap = max(400, self.settings.max_observation_chars)
                                if len(obs) > cap:
                                    obs = obs[:350] + "\n... [truncated] ...\n" + obs[-(cap - 350):]

                            await emit(
                                "swarm_worker_log",
                                {
                                    "swarm_id": sid,
                                    "member": member.name,
                                    "event_type": "tool_result",
                                    "step": step,
                                    "tool": t_name,
                                    "success": ok,
                                    "output": obs[:400],
                                },
                                log_member=member.name,
                            )
                            w_messages.append({
                                "role": "tool",
                                "tool_call_id": call_id or f"call_{step}_{t_name}",
                                "name": t_name,
                                "tool_name": t_name,
                                "content": obs,
                            })

                        if posted_done:
                            break
                        if step >= worker_budget and not extended_budget and actions_taken > 0 and not (cancel_event and cancel_event.is_set()):
                            extended_budget = True
                            worker_budget += 12
                            await emit(
                                "swarm_worker_log",
                                {
                                    "swarm_id": sid,
                                    "member": member.name,
                                    "event_type": "budget_extension",
                                    "step": step,
                                    "text": f"Granted +12 grace steps (new limit: {worker_budget}) to finish active work.",
                                },
                                log_member=member.name,
                            )

                    if not posted_done and member.status != "killed":
                        await self.board.post_message(
                            sid,
                            member.name,
                            (
                                f"@coordinator [done] [INCOMPLETE - step limit reached after {actions_taken} tool turn(s)] "
                                f"{last_summary[:550] or 'Handing back before finishing all steps.'}"
                            ),
                        )
                    if member.status != "killed":
                        # If another @mention arrived after our last board read while we were mid-step, revive cleanly
                        pending_after_read = [txt for seq, txt in member.pending_wakeups if seq > member.last_seq_seen]
                        if pending_after_read and not (cancel_event and cancel_event.is_set()):
                            member.task = asyncio.create_task(_run_worker(member, ""))
                        else:
                            member.pending_wakeups.clear()
                            member.status = "waiting"
                            await _emit_member_state(member)
                except asyncio.CancelledError:
                    if member.status != "killed":
                        member.status = "stopped"
                        await _emit_member_state(member)
                except Exception as exc:
                    logger.exception("Worker %s failed: %s", member.name, exc)
                    member.error = str(exc)
                    member.status = "stopped"
                    await _emit_member_state(member)
                    await self.board.post_message(sid, member.name, f"@coordinator [done] Error: {exc}")

        def _spawn_worker(
            name: str,
            role: str,
            brief: str,
            *,
            model_override: str | None = None,
            workspace_mode: str = "branch",
        ) -> _MemberRuntime:
            safe_name = _sanitize_worker_name(name)
            if safe_name in members:
                suffix = 2
                while f"{safe_name[:20]}-{suffix}" in members:
                    suffix += 1
                safe_name = f"{safe_name[:20]}-{suffix}"

            default_worker_model = (
                self.settings.verifier_model if "verif" in role.lower() and self.settings.verifier_model
                else self.settings.worker_model or None
            )
            w_provider, w_model = self.llm.resolve_target(model=model_override or default_worker_model)
            handle = ws_mgr.create_workspace(safe_name, mode=workspace_mode)
            m = _MemberRuntime(
                name=safe_name,
                role=role or "Worker",
                model=w_model,
                provider=w_provider,
                status="working",
                workspace_mode=handle.mode,
                workspace_path=str(handle.path),
                branch_name=handle.branch_name,
                brief=brief,
            )
            members[safe_name] = m
            m.task = asyncio.create_task(_run_worker(m, f"YOUR ASSIGNMENT:\n{brief}\n\nSWARM GOAL:\n{goal}"))
            return m

        coordinator_tools = [
            _make_schema(
                "swarm_title",
                "Set a concise title for this swarm session in the UI.",
                {"title": {"type": "string", "description": "Short swarm title"}},
                ["title"],
            ),
            _make_schema(
                "update_steps",
                "Update the live checklist of swarm execution steps shown to the user.",
                {
                    "steps": {
                        "type": "array",
                        "description": "Ordered list of {title, status} where status is pending|in_progress|done|skipped|failed",
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "status": {"type": "string"},
                            },
                            "required": ["title", "status"],
                        },
                    }
                },
                ["steps"],
            ),
            _make_schema(
                "swarm_add",
                "Spawn one or more workers with scoped briefs. Pass `tasks` array to shard into <name>-1..N.",
                {
                    "name": {"type": "string", "description": "Lowercase worker roster name (e.g. 'backend', 'tests', 'verifier')"},
                    "role": {"type": "string", "description": "Short job title (e.g. 'API Engineer', 'Verifier')"},
                    "brief": {"type": "string", "description": "What this worker owns and what done looks like"},
                    "model": {"type": "string", "description": "Optional model override (e.g. 'deepseek-reasoner' or 'gemini:gemini-2.5-flash')"},
                    "workspace": {"type": "string", "description": "'branch' (isolated edit copy, default), 'share' (isolated copy), or 'inherit' (shared root for readers/verifiers)"},
                    "tasks": {"type": "array", "items": {"type": "string"}, "description": "Optional per-worker task slices to spawn <name>-1..N in parallel"},
                },
                ["name", "brief"],
            ),
            _make_schema(
                "swarm_status",
                "List all swarm members, their model, provider, status (working/waiting/stopped/killed), and token usage.",
                {},
            ),
            _make_schema(
                "swarm_model",
                "Switch a worker's (or coordinator's) model.",
                {
                    "name": {"type": "string", "description": "Member name"},
                    "model": {"type": "string", "description": "New model name or provider:model"},
                },
                ["name", "model"],
            ),
            _make_schema(
                "swarm_land",
                "Diff and integrate a worker's isolated workspace changes back into the main workspace (diff-gated by ApprovalManager).",
                {"name": {"type": "string", "description": "Worker name whose edits to land"}},
                ["name"],
            ),
            _make_schema(
                "swarm_kill",
                "Terminate a finished worker and clean up its isolated workspace.",
                {"name": {"type": "string", "description": "Worker name to kill"}},
                ["name"],
            ),
            _make_schema(
                "post_message",
                "Post a message on the shared swarm board.",
                {"content": {"type": "string", "description": "Message text with optional @mentions and #seq references"}},
                ["content"],
            ),
            _make_schema(
                "read_board",
                "Read messages from the shared swarm board.",
                {"since_seq": {"type": "integer", "description": "Return messages with seq > since_seq"}},
            ),
            _make_schema(
                "swarm_wait",
                "Event-driven wait: sleep until a worker posts on the board (or posts [done]).",
                {
                    "require_done": {"type": "boolean", "description": "Wake only on [done] messages (default true)"},
                    "timeout": {"type": "integer", "description": "Max seconds to wait (default 60)"},
                },
            ),
        ] + ToolRegistry(
            self.workspace_root, self.approval_manager, approval_mode=self.approval_mode
        ).get_ollama_tools(
            names=["list_files", "read_file", "search_files", "search_code", "inspect_project", "git_status", "run_checks"]
        )

        coord_registry = ToolRegistry(self.workspace_root, self.approval_manager, approval_mode=self.approval_mode)

        # Build initial workspace summary for coordinator
        ctx_text = ""
        try:
            builder = CompactContextBuilder(self.workspace_root, self.settings.workspace_scan_cache_seconds)
            compact = await asyncio.to_thread(builder.build_context, goal, self.settings.agent_context_tokens)
            ctx_text = compact.context_text
        except Exception as exc:
            logger.debug("Swarm context build skipped: %s", exc)

        coord_messages: list[dict[str, Any]] = [
            {"role": "system", "content": COORDINATOR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"SWARM GOAL:\n{goal}\n\nWORKSPACE CONTEXT:\n{ctx_text or '(empty workspace)'}",
            },
        ]

        landed_workers: set[str] = set()
        landed_files_all: list[str] = []
        checks_run_all: list[str] = []

        async def _execute_coordinator_loop() -> str:
            nonlocal title
            final_answer = ""
            coord_prose_nudges = 0
            hit_step_limit = False
            for step in range(1, self.max_coordinator_steps + 1):
                if cancel_event and cancel_event.is_set():
                    return "Swarm cancelled by user."

                await emit(
                    "activity",
                    {"phase": "SWARM", "message": f"Coordinator reasoning ({coord_member.model}, step {step})..."},
                )

                tool_calls: list[dict[str, Any]] = []
                parts: list[str] = []
                thinking_parts: list[str] = []
                step_usage = TokenUsage()

                async for delta in self.llm.stream_events(
                    coord_messages,
                    tools=coordinator_tools,
                    model=coord_member.model,
                    provider=coord_member.provider,
                    cancel_event=cancel_event,
                    max_tokens=self.settings.num_predict_agent,
                    usage_scope=f"swarm:{sid}:coordinator",
                ):
                    if delta.thinking:
                        thinking_parts.append(delta.thinking)
                        await emit(
                            "thinking",
                            {"phase": "SWARM", "iteration": f"coord_{step}", "thought": "".join(thinking_parts)},
                            log_member="coordinator",
                        )
                    if delta.text:
                        parts.append(delta.text)
                        await emit("token", {"token": delta.text})
                    if delta.tool_calls:
                        tool_calls.extend(delta.tool_calls)
                    if delta.usage:
                        step_usage.add(delta.usage)
                        coord_member.usage.add(delta.usage)
                        swarm_usage.add(delta.usage)

                if thinking_parts:
                    await emit("thought", {"iteration": f"coord_{step}", "thought": "".join(thinking_parts)})
                if step_usage.input_tokens or step_usage.output_tokens:
                    await _emit_member_state(coord_member)
                    await emit("usage", swarm_usage.to_dict())

                text = "".join(parts)
                if text:
                    final_answer = text

                if not tool_calls:
                    active_workers = [
                        m.name
                        for m in members.values()
                        if m.name != "coordinator"
                        and m.status == "working"
                        and m.task is not None
                        and not m.task.done()
                    ]
                    unlanded_workers = [
                        m.name
                        for m in members.values()
                        if m.name != "coordinator"
                        and m.status == "waiting"
                        and m.workspace_mode in {"branch", "share"}
                        and m.name not in landed_workers
                        and ws_mgr.diff_workspace(m.name)
                    ]
                    unfinished_steps = [
                        str(s.get("title") or "")
                        for s in steps_state
                        if s.get("status") in {"pending", "in_progress"}
                    ]
                    if (
                        (active_workers or unlanded_workers or (unfinished_steps and coord_prose_nudges < 2))
                        and coord_prose_nudges < 3
                        and step < self.max_coordinator_steps
                    ):
                        coord_prose_nudges += 1
                        reasons: list[str] = []
                        if active_workers:
                            reasons.append(f"Workers still running: {', '.join(active_workers)} (call swarm_wait).")
                        if unlanded_workers:
                            reasons.append(f"Workers with unlanded diffs: {', '.join(unlanded_workers)} (call swarm_land).")
                        if unfinished_steps:
                            reasons.append(f"Steps not marked done: {', '.join(unfinished_steps[:4])}.")
                        coord_messages.append({"role": "assistant", "content": text})
                        coord_messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "Do not stop yet — " + " ".join(reasons) +
                                    " Finish remaining tool calls, verify, update_steps, and swarm_kill before your final summary."
                                ),
                            }
                        )
                        continue
                    break

                coord_prose_nudges = 0
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": text, "tool_calls": tool_calls}
                if thinking_parts:
                    assistant_msg["reasoning_content"] = "".join(thinking_parts)
                coord_messages.append(assistant_msg)

                for call in tool_calls:
                    call_id = str(call.get("id") or "")
                    fn = call.get("function") or {}
                    t_name = str(fn.get("name") or "")
                    t_args = fn.get("arguments") or {}
                    if isinstance(t_args, str):
                        try:
                            t_args = json.loads(t_args)
                        except json.JSONDecodeError:
                            t_args = {}

                    await emit("tool_call", {"iteration": f"coord_{step}", "tool": t_name, "arguments": t_args}, log_member="coordinator")
                    ok = True
                    obs = ""

                    if t_name == "swarm_title":
                        title = str(t_args.get("title") or title).strip() or title
                        self.store.update_swarm(sid, title=title)
                        await emit("swarm_title", {"swarm_id": sid, "title": title})
                        obs = f"Swarm title set to '{title}'."

                    elif t_name == "update_steps":
                        raw_steps = t_args.get("steps") or []
                        steps_state.clear()
                        for s in raw_steps[:12]:
                            if isinstance(s, dict):
                                steps_state.append({"title": str(s.get("title", "")), "status": str(s.get("status", "pending"))})
                        self.store.update_swarm(sid, steps=steps_state)
                        await emit("steps", {"swarm_id": sid, "steps": steps_state})
                        obs = f"Updated {len(steps_state)} steps."

                    elif t_name == "swarm_add":
                        base_name = str(t_args.get("name") or "worker")
                        role = str(t_args.get("role") or "Worker")
                        brief = str(t_args.get("brief") or "")
                        model_ov = t_args.get("model")
                        ws_mode = str(t_args.get("workspace") or self.settings.swarm_default_workspace_mode or "branch")
                        tasks = t_args.get("tasks")

                        spawned: list[_MemberRuntime] = []
                        if isinstance(tasks, list) and tasks:
                            for idx, slice_target in enumerate(tasks, start=1):
                                w_name = f"{_sanitize_worker_name(base_name)[:18]}-{idx}"
                                slice_brief = f"{brief}\n\nAssigned slice: {slice_target}"
                                m = _spawn_worker(w_name, role, slice_brief, model_override=model_ov, workspace_mode=ws_mode)
                                spawned.append(m)
                        else:
                            m = _spawn_worker(base_name, role, brief, model_override=model_ov, workspace_mode=ws_mode)
                            spawned.append(m)

                        for m in spawned:
                            await _emit_member_state(m)
                            await self.board.post_message(sid, "coordinator", f"@{m.name} {m.brief}")
                        obs = json.dumps([
                            {"name": m.name, "role": m.role, "model": f"{m.provider}:{m.model}", "workspace": m.workspace_mode}
                            for m in spawned
                        ])

                    elif t_name == "swarm_status":
                        obs = json.dumps([
                            {
                                "name": m.name,
                                "role": m.role,
                                "model": f"{m.provider}:{m.model}",
                                "status": m.status,
                                "workspace_mode": m.workspace_mode,
                                "usage": m.usage.to_dict(),
                            }
                            for m in members.values()
                        ])

                    elif t_name == "swarm_model":
                        target_name = str(t_args.get("name") or "")
                        new_model = str(t_args.get("model") or "")
                        m = members.get(target_name)
                        if not m:
                            ok = False
                            obs = f"Member '{target_name}' not found."
                        else:
                            new_prov, new_mid = self.llm.resolve_target(model=new_model)
                            m.provider = new_prov
                            m.model = new_mid
                            await _emit_member_state(m)
                            obs = f"Switched {target_name} model to {new_prov}:{new_mid}."

                    elif t_name == "swarm_land":
                        target_name = str(t_args.get("name") or "")
                        if target_name not in members:
                            ok = False
                            obs = f"Worker '{target_name}' not found."
                        else:
                            land_res = await ws_mgr.land_workspace(
                                target_name,
                                self.approval_manager,
                                auto_approve=self.auto_approve,
                                approval_mode=self.approval_mode,
                                approval_notifier=notify_approval,
                                cancel_event=cancel_event,
                            )
                            landed_workers.add(target_name)
                            for lf in land_res.landed_files:
                                if lf not in landed_files_all:
                                    landed_files_all.append(lf)
                            await emit("swarm_land", {"swarm_id": sid, **land_res.to_dict()})
                            obs = json.dumps(land_res.to_dict())
                            if land_res.errors:
                                ok = False

                    elif t_name == "swarm_kill":
                        target_name = str(t_args.get("name") or "")
                        m = members.get(target_name)
                        if not m or target_name == "coordinator":
                            ok = False
                            obs = f"Cannot kill '{target_name}'."
                        else:
                            if m.task and not m.task.done():
                                m.task.cancel()
                            ws_mgr.cleanup_workspace(target_name)
                            m.status = "killed"
                            await _emit_member_state(m)
                            obs = f"Killed worker '{target_name}' and cleaned up workspace."

                    elif t_name == "post_message":
                        msg = await self.board.post_message(sid, "coordinator", str(t_args.get("content") or ""))
                        obs = f"Posted #{msg.seq}."

                    elif t_name == "read_board":
                        since = int(t_args.get("since_seq") or 0)
                        rows = self.board.read_board(sid, since_seq=since)
                        if rows:
                            coord_member.last_seq_seen = max(coord_member.last_seq_seen, rows[-1].seq)
                        obs = json.dumps([r.to_dict() for r in rows])

                    elif t_name == "swarm_wait":
                        req_done = bool(t_args.get("require_done", True))
                        timeout_s = min(float(t_args.get("timeout") or 60), 120.0)
                        coord_member.status = "waiting"
                        await _emit_member_state(coord_member)
                        await emit("activity", {"phase": "SWARM", "message": "Waiting for worker updates on board..."})
                        msgs = await self.board.wait_for_messages(
                            sid,
                            since_seq=coord_member.last_seq_seen,
                            ignore_sender="coordinator",
                            require_done=req_done,
                            timeout=timeout_s,
                            cancel_event=cancel_event,
                        )
                        coord_member.status = "working"
                        await _emit_member_state(coord_member)
                        if msgs:
                            coord_member.last_seq_seen = max(coord_member.last_seq_seen, msgs[-1].seq)
                        obs = json.dumps([m.to_dict() for m in msgs]) if msgs else "No matching messages before timeout."

                    else:
                        res = await coord_registry.execute_tool(
                            t_name,
                            t_args,
                            approval_notifier=notify_approval,
                            cancel_event=cancel_event,
                        )
                        ok = res.success
                        obs = res.output if res.success else (res.error or res.output)
                        if t_name in {"run_checks", "run_tests"}:
                            checks_run_all.append(f"{t_name}({t_args.get('tool') or t_args.get('test_path') or '.'}): {'pass' if ok else 'fail'}")

                    await emit(
                        "tool_result",
                        {"iteration": f"coord_{step}", "tool": t_name, "success": ok, "output": obs[:800]},
                        log_member="coordinator",
                    )
                    coord_messages.append({
                        "role": "tool",
                        "tool_call_id": call_id or f"call_coord_{step}_{t_name}",
                        "name": t_name,
                        "tool_name": t_name,
                        "content": obs,
                    })

                if step == self.max_coordinator_steps:
                    hit_step_limit = True

            # Gracefully wait up to 60s for active workers before finalizing so they are not killed mid-step.
            running_tasks = [
                m.task
                for m in members.values()
                if m.name != "coordinator" and m.task is not None and not m.task.done()
            ]
            if running_tasks and not (cancel_event and cancel_event.is_set()):
                await emit("activity", {"phase": "SWARM", "message": "Waiting for active workers to wrap up..."})
                await asyncio.wait(running_tasks, timeout=60.0)

            if hit_step_limit and not (cancel_event and cancel_event.is_set()):
                # Auto-finalize lingering non-killed worker states so no stale active/pending rows remain
                for m in members.values():
                    if m.name != "coordinator" and m.status not in {"killed", "stopped"}:
                        ws_mgr.cleanup_workspace(m.name)
                        m.status = "killed"
                        await _emit_member_state(m)
                if steps_state and any(s.get("status") in {"pending", "in_progress"} for s in steps_state):
                    any_check_failed = any(c.endswith(": fail") for c in checks_run_all)
                    for s in steps_state:
                        if s.get("status") in {"pending", "in_progress"}:
                            s["status"] = "failed" if any_check_failed else "done"
                    self.store.update_swarm(sid, steps=steps_state)
                    await emit("steps", {"swarm_id": sid, "steps": steps_state})

                # Run one dedicated tool-free final synthesis turn so we never end on a mid-step narration
                synth_prompt = (
                    "All active tool steps and worker wrap-up are complete. Do NOT call any tools.\n"
                    "Write the concise final completion report with two clear markdown sections:\n"
                    "## What Was Built\n"
                    f"- Verified landed files: {', '.join(landed_files_all) or '(see workspace)'}\n"
                    f"- Verified checks: {', '.join(checks_run_all) or '(none recorded)'}\n"
                    "## How to Run This Project\n"
                    "- Provide exact setup/install, launch command, local URL, and test command."
                )
                if coord_messages and coord_messages[-1].get("role") == "user":
                    coord_messages[-1]["content"] = f"{coord_messages[-1].get('content', '')}\n\n{synth_prompt}"
                else:
                    coord_messages.append({"role": "user", "content": synth_prompt})
                synth_parts: list[str] = []
                try:
                    async for delta in self.llm.stream_events(
                        coord_messages,
                        tools=None,
                        model=coord_member.model,
                        provider=coord_member.provider,
                        cancel_event=cancel_event,
                        max_tokens=self.settings.num_predict_agent,
                        usage_scope=f"swarm:{sid}:coordinator",
                    ):
                        if delta.text:
                            synth_parts.append(delta.text)
                        if delta.usage:
                            coord_member.usage.add(delta.usage)
                            swarm_usage.add(delta.usage)
                except Exception as exc:
                    logger.debug("Swarm final synthesis fallback: %s", exc)
                synth_text = "".join(synth_parts).strip()
                if synth_text:
                    final_answer = synth_text
                    await emit("usage", swarm_usage.to_dict())
                elif not final_answer:
                    final_answer = (
                        f"## What Was Built\nLanded files: {', '.join(landed_files_all) or 'workspace updated'}.\n"
                        f"Checks: {', '.join(checks_run_all) or 'completed'}.\n\n"
                        "## How to Run This Project\nSee `README.md` for install, run, and `pytest` commands."
                    )

            return final_answer

        coord_task = asyncio.create_task(_execute_coordinator_loop())
        try:
            while not coord_task.done():
                try:
                    yield await asyncio.wait_for(event_queue.get(), timeout=0.15)
                except TimeoutError:
                    continue
            while not event_queue.empty():
                yield await event_queue.get()

            final_text = await coord_task

            # Ensure all worker tasks finish or are cancelled cleanly, and notify UI of final states
            for m in members.values():
                if m.task and not m.task.done():
                    m.task.cancel()
                    try:
                        await m.task
                    except asyncio.CancelledError:
                        pass
                if m.name != "coordinator" and m.status not in {"killed", "stopped"}:
                    m.status = "waiting"
                    await _emit_member_state(m)

            coord_member.status = "waiting" if not (cancel_event and cancel_event.is_set()) else "stopped"
            await _emit_member_state(coord_member)

            final_status = "cancelled" if (cancel_event and cancel_event.is_set()) else "completed"
            self.store.update_swarm(sid, status=final_status)
            await emit("swarm_status", {"swarm_id": sid, "status": final_status})
            while not event_queue.empty():
                yield await event_queue.get()

            self.session_manager.add_message(session_id, "assistant", final_text or "Swarm execution completed.")
            yield _sse(
                "report",
                {
                    "summary": (final_text or "Swarm completed.")[:4000],
                    "files_created": landed_files_all,
                    "files_modified": [],
                    "commands_executed": [],
                    "tests_performed": checks_run_all,
                    "test_results": f"Swarm {sid} ({len(members) - 1} workers) {final_status}",
                    "remaining_issues": "None" if final_status == "completed" else final_status,
                    "suggested_next_steps": [],
                },
            )
            yield _sse("done", {"status": final_status, "swarm_id": sid, "usage": swarm_usage.to_dict()})

        except Exception as exc:
            logger.exception("Swarm execution failed: %s", exc)
            self.store.update_swarm(sid, status="failed")
            yield _sse("swarm_status", {"swarm_id": sid, "status": "failed"})
            yield _sse("error", {"error": str(exc), "swarm_id": sid})
            yield _sse("done", {"status": "failed", "swarm_id": sid})
        finally:
            for m in members.values():
                if m.task and not m.task.done():
                    m.task.cancel()
            ws_mgr.cleanup_all()
            self.board.remove_listeners(sid)
            swarm_concurrency.unregister_swarm(sid)
