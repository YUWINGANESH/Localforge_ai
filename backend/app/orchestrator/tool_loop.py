"""Model-driven tool-calling loop powered by the multi-provider LLMRouter."""
import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from app.config.settings import Settings
from app.context.context_builder import CompactContextBuilder
from app.llm.base import TokenUsage
from app.llm.ollama_client import OllamaClient
from app.llm.providers import get_model_context_window
from app.llm.router import LLMRouter
from app.memory.project_memory import MemoryService
from app.memory.session_manager import SessionManager
from app.orchestrator.tool_helpers import (
    append_tool_turn_to_history,
    check_context_warning,
    estimate_messages_tokens,
    parse_tool_call_args,
)
from app.schemas.approval import ApprovalRequest
from app.tools.registry import ToolRegistry, ToolResult

logger = logging.getLogger(__name__)

MAX_TOOL_STEPS = 12
_DUPLICATE_CALL_ABORT_THRESHOLD = 3
_PARSE_ERROR_ABORT_THRESHOLD = 3
_CONSECUTIVE_PARSE_ERROR_ABORT_THRESHOLD = 5
_COMPACTED_CONTEXT_HEADER = "[CONVERSATION CONTEXT COMPACTED — EARLIER STEPS SUMMARIZED]"
_PRIOR_HISTORY_HEADER = "[EARLIER CONVERSATION SUMMARY]"
_FILE_WRITE_TOOLS = frozenset({"create_file", "write_file", "append_file", "edit_file"})
_CHECK_EXEC_TOOLS = frozenset({"run_checks", "run_python_file", "run_tests"})
_FILE_FAIL_RE = re.compile(
    r"\b(?:already exists|does not exist|not found|cannot be empty|not a regular file|"
    r"are identical|loop blocked|blocked|permission denied|outside workspace|"
    r"escapes workspace|invalid|failed|error|exception|traceback)\b",
    re.IGNORECASE,
)
_FILE_OK_RE = re.compile(
    r"^(?:successfully\b|no changes detected\b|ok(?:$|\s|:))|\b(?:created|wrote|appended|edited|updated)\b",
    re.IGNORECASE,
)
_READ_MISSING_RE = re.compile(
    r"\b(?:file not found|does not exist|not a regular file|fileaccesserror|no such file)\b",
    re.IGNORECASE,
)
_EXIT_CODE_RE = re.compile(r"\bexit code\s+(-?\d+)\b", re.IGNORECASE)


def _find_safe_cuts(messages: list[dict[str, Any]], min_idx: int) -> list[int]:
    """Return message indices > min_idx where no tool_calls are open and the message is not a tool role."""
    open_ids: set[str] = set()
    unkeyed_open = 0
    cuts: list[int] = []
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if idx > min_idx and not open_ids and unkeyed_open == 0 and role != "tool":
            cuts.append(idx)
        if role == "assistant":
            open_ids.clear()
            unkeyed_open = 0
            for tc in msg.get("tool_calls") or []:
                if isinstance(tc, dict):
                    tc_id = tc.get("id")
                    if tc_id:
                        open_ids.add(str(tc_id))
                    else:
                        unkeyed_open += 1
        elif role == "tool":
            tc_id = msg.get("tool_call_id")
            if tc_id and str(tc_id) in open_ids:
                open_ids.remove(str(tc_id))
            elif unkeyed_open > 0:
                unkeyed_open -= 1
            elif open_ids:
                open_ids.pop()
        else:
            open_ids.clear()
            unkeyed_open = 0
    return cuts


def _decode_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}


def _bounded_join(items: list[str], *, sep: str, max_items: int, max_chars: int) -> str:
    kept = list(items[-max_items:])
    dropped = len(items) - len(kept)
    while len(sep.join(kept)) > max_chars and len(kept) > 1:
        kept.pop(0)
        dropped += 1
    if dropped > 0:
        return f"(+{dropped} earlier){sep}" + sep.join(kept)
    return sep.join(kept)


def _summarize_tool_loop_slice(dropped: list[dict[str, Any]], *, header: str) -> str:
    """Summarize dropped conversation or tool turns without swarm-specific checkpoint wording."""
    prior_notes: list[str] = []
    files_read: dict[str, str] = {}
    file_outcomes: dict[str, str] = {}
    checks_latest: dict[str, str] = {}
    other_tools: list[str] = []
    convo_snippets: list[str] = []

    for idx, msg in enumerate(dropped):
        role = msg.get("role")
        if role == "assistant":
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                text = str(msg.get("content") or "").strip()
                if text and text not in {
                    "Reviewing earlier tool progress.",
                    "Understood, continuing.",
                    "Understood, using earlier conversation summary.",
                }:
                    snippet = re.sub(r"\s+", " ", text)[:160]
                    convo_snippets.append(f"Assistant: {snippet}")
                continue

            tool_msgs: list[dict[str, Any]] = []
            j = idx + 1
            while j < len(dropped) and dropped[j].get("role") == "tool":
                tool_msgs.append(dropped[j])
                j += 1
            by_call_id = {
                str(tm.get("tool_call_id")): tm for tm in tool_msgs if tm.get("tool_call_id")
            }

            for tc_idx, tc in enumerate(tool_calls):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                t_name = str(fn.get("name") or "")
                args = _decode_args(fn.get("arguments"))
                tc_id = str(tc.get("id") or "")
                matched = by_call_id.get(tc_id) if tc_id else None
                if matched is None and tc_idx < len(tool_msgs):
                    cand = tool_msgs[tc_idx]
                    if not tc_id or not cand.get("tool_call_id"):
                        matched = cand
                obs = str(matched.get("content") or "") if matched is not None else ""

                path = str(args.get("path") or args.get("file_path") or "").strip().replace("\\", "/")
                while path.startswith("./"):
                    path = path[2:]

                if t_name == "read_file" and path:
                    if obs and _READ_MISSING_RE.search(obs):
                        files_read.setdefault(path, "not found")
                    else:
                        files_read.pop(path, None)
                        files_read[path] = "read"
                elif t_name in _FILE_WRITE_TOOLS and path:
                    if _FILE_FAIL_RE.search(obs):
                        outcome = "failed"
                    elif _FILE_OK_RE.search(obs.strip()):
                        outcome = "succeeded"
                    else:
                        outcome = "ran"
                    file_outcomes.pop(path, None)
                    file_outcomes[path] = f"{t_name}: {outcome}"
                elif t_name in _CHECK_EXEC_TOOLS:
                    target = str(args.get("target") or args.get("test_path") or path or ".").strip()
                    label = f"{t_name}({target})"
                    m = _EXIT_CODE_RE.search(obs)
                    if m:
                        status = "PASS" if int(m.group(1)) == 0 else f"FAIL (exit {m.group(1)})"
                    elif "failed" in obs.lower() or "error" in obs.lower():
                        status = "FAIL"
                    elif "passed" in obs.lower() or "all checks passed" in obs.lower():
                        status = "PASS"
                    else:
                        status = "ran"
                    checks_latest.pop(label, None)
                    checks_latest[label] = status
                elif t_name:
                    arg_hint = path or str(args.get("directory") or args.get("query") or args.get("command") or "")
                    entry = f"{t_name}({arg_hint[:40]})" if arg_hint else t_name
                    if entry not in other_tools:
                        other_tools.append(entry)
        elif role == "user":
            content = str(msg.get("content") or "").strip()
            if content.startswith((_COMPACTED_CONTEXT_HEADER, _PRIOR_HISTORY_HEADER)):
                for line in content.splitlines()[1:]:
                    line = line.strip()
                    if line and line not in prior_notes:
                        prior_notes.append(line[:200])
            elif content:
                snippet = re.sub(r"\s+", " ", content)[:160]
                convo_snippets.append(f"User: {snippet}")

    lines = [header]
    if prior_notes:
        lines.append("Earlier summary: " + _bounded_join(prior_notes, sep=" ; ", max_items=6, max_chars=700))
    if convo_snippets:
        lines.append("Earlier turns: " + _bounded_join(convo_snippets, sep=" | ", max_items=6, max_chars=700))
    if files_read:
        read_entries = [
            f"{p} (not found)" if st == "not found" else p for p, st in files_read.items()
        ]
        lines.append("Files read: " + _bounded_join(read_entries, sep=", ", max_items=20, max_chars=700))
    if file_outcomes:
        write_entries = [f"{p} ({desc})" for p, desc in file_outcomes.items()]
        lines.append(
            "Files created/edited: " + _bounded_join(write_entries, sep=" | ", max_items=20, max_chars=800)
        )
    if checks_latest:
        check_entries = [f"{lbl} -> {st}" for lbl, st in checks_latest.items()]
        lines.append("Checks run: " + _bounded_join(check_entries, sep=" | ", max_items=10, max_chars=600))
    if other_tools:
        lines.append("Other tools: " + _bounded_join(other_tools, sep=", ", max_items=15, max_chars=500))
    if len(lines) == 1:
        lines.append("Earlier steps were compacted to preserve context budget.")
    return "\n".join(lines)


def _compact_tool_loop_messages(
    messages: list[dict[str, Any]],
    *,
    anchor_count: int,
    context_window: int,
) -> tuple[list[dict[str, Any]], int]:
    """Compact tool/conversation history near context_window while preserving prior turns and tool pairing."""
    if context_window <= 0 or len(messages) <= 2:
        return messages, anchor_count

    trigger_tokens = max(100, int(context_window * 0.75))
    target_tokens = max(80, int(context_window * 0.65))
    current = list(messages)
    cur_anchor = max(1, min(anchor_count, len(current)))

    # Phase 1: Compact older tool turns after cur_anchor so prior conversation turns stay intact.
    if len(current) > cur_anchor and estimate_messages_tokens(current) >= trigger_tokens:
        safe_cuts = _find_safe_cuts(current, cur_anchor)
        if safe_cuts:
            desired_cut = max(cur_anchor + 1, len(current) - 6)
            start_pos = 0
            for idx, c in enumerate(safe_cuts):
                if c <= desired_cut:
                    start_pos = idx
                else:
                    break

            best_candidate: list[dict[str, Any]] | None = None
            best_tokens = estimate_messages_tokens(current)
            for pos in range(start_pos, len(safe_cuts)):
                cut = safe_cuts[pos]
                dropped = current[cur_anchor:cut]
                if not dropped:
                    continue
                summary = _summarize_tool_loop_slice(dropped, header=_COMPACTED_CONTEXT_HEADER)
                tail = current[cut:]
                bridge: list[dict[str, Any]] = []
                if current[cur_anchor - 1].get("role") == "user":
                    bridge.append({"role": "assistant", "content": "Reviewing earlier tool progress."})
                bridge.append({"role": "user", "content": summary})
                if tail and tail[0].get("role") == "user":
                    bridge.append({"role": "assistant", "content": "Understood, continuing."})
                candidate = list(current[:cur_anchor]) + bridge + tail
                cand_tokens = estimate_messages_tokens(candidate)
                if cand_tokens < best_tokens:
                    best_candidate = candidate
                    best_tokens = cand_tokens
                if cand_tokens <= target_tokens:
                    break
            if best_candidate is not None:
                current = best_candidate

    # Phase 2: If still above trigger and multi-turn prior history exists, summarize only oldest prior turns.
    if estimate_messages_tokens(current) >= trigger_tokens and cur_anchor > 3:
        current_user_idx = (
            cur_anchor - 1
            if cur_anchor - 1 >= 1 and current[cur_anchor - 1].get("role") == "user"
            else cur_anchor
        )
        if current_user_idx > 2:
            user_boundaries = [
                idx for idx in range(2, current_user_idx) if current[idx].get("role") == "user"
            ]
            user_boundaries.append(current_user_idx)
            best_candidate = None
            best_anchor = cur_anchor
            best_tokens = estimate_messages_tokens(current)
            for prior_cut in user_boundaries:
                dropped_prior = current[1:prior_cut]
                if len(dropped_prior) < 2 and prior_cut < current_user_idx:
                    continue
                summary = _summarize_tool_loop_slice(dropped_prior, header=_PRIOR_HISTORY_HEADER)
                kept_prior = current[prior_cut:current_user_idx]
                tail_after_prior = current[current_user_idx:]
                bridge: list[dict[str, Any]] = [{"role": "user", "content": summary}]
                next_role = (
                    kept_prior[0].get("role")
                    if kept_prior
                    else (tail_after_prior[0].get("role") if tail_after_prior else "")
                )
                if next_role == "user":
                    bridge.append(
                        {"role": "assistant", "content": "Understood, using earlier conversation summary."}
                    )
                candidate = [current[0]] + bridge + kept_prior + tail_after_prior
                cand_tokens = estimate_messages_tokens(candidate)
                if cand_tokens < best_tokens:
                    best_candidate = candidate
                    best_anchor = 1 + len(bridge) + len(kept_prior) + (cur_anchor - current_user_idx)
                    best_tokens = cand_tokens
                if cand_tokens <= target_tokens:
                    break
            if best_candidate is not None:
                current = best_candidate
                cur_anchor = best_anchor

    return current, cur_anchor

TOOL_SYSTEM_PROMPT = (
    "You are LocalForge-AI 3.0, an autonomous software engineering assistant running inside the "
    "user's VS Code workspace with real file, search, test, and git tools.\n"
    "Rules:\n"
    "1. Use a tool whenever the user asks about the project's files or wants code created, changed, "
    "deleted, run, or tested.\n"
    "2. Never reply that you cannot access the user's files; call the appropriate tool instead.\n"
    "3. Read a file with read_file before modifying or rewriting it. For large files (>2 KB), create a small starter file with create_file and append chunks with append_file.\n"
    "4. Answer directly in prose when no tool is needed (explanations, general questions, advice).\n"
    "5. Never claim a command or test ran unless a tool result confirms it.\n"
    "6. When finishing a coding task or project build, always explain clearly '## What Was Built' "
    "(files created/edited and verified checks) and '## How to Run This Project' (setup, launch command, URL, and test command)."
)


class ToolLoop:
    """Runs one assistant turn using native function calling across cloud or local providers."""

    def __init__(
        self,
        workspace_root: Path,
        ollama_client: OllamaClient | None,
        registry: ToolRegistry,
        settings: Settings,
        session_manager: SessionManager,
        max_steps: int = MAX_TOOL_STEPS,
        llm_router: LLMRouter | None = None,
        memory_service: MemoryService | None = None,
    ):
        self.workspace_root = workspace_root.resolve()
        self.ollama = ollama_client
        self.llm = llm_router or LLMRouter(settings=settings, ollama_client=ollama_client)
        self.registry = registry
        self.settings = settings
        self.session_manager = session_manager
        self.max_steps = max(1, max_steps)
        self.tools = registry.get_ollama_tools()
        self.memory_service = (
            memory_service if memory_service is not None else MemoryService(store=session_manager.store)
        )

    @staticmethod
    def _sse(event_type: str, data: dict[str, Any]) -> str:
        return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"

    def _truncate(self, text: str) -> str:
        cap = max(400, self.settings.max_observation_chars)
        if len(text) <= cap:
            return text
        return text[:350] + "\n... [Middle output truncated] ...\n" + text[-(cap - 350):]

    async def _system_message(self, prompt: str) -> str:
        builder = CompactContextBuilder(
            self.workspace_root,
            cache_ttl_seconds=self.settings.workspace_scan_cache_seconds,
        )
        try:
            compact = await asyncio.to_thread(
                builder.build_context,
                prompt,
                self.settings.agent_context_tokens,
            )
            context_text = compact.context_text
        except Exception as exc:
            logger.warning("Could not build workspace context for tool loop: %s", exc)
            context_text = ""

        try:
            mem_block = self.memory_service.get_compact_prompt_memory(
                str(self.workspace_root),
                prompt,
            )
        except Exception as exc:
            logger.warning("Could not load project memory for tool loop: %s", exc)
            mem_block = ""

        sections = [TOOL_SYSTEM_PROMPT]
        if context_text:
            sections.append(f"WORKSPACE CONTEXT:\n{context_text}")
        if mem_block:
            sections.append(f"PERSISTENT PROJECT MEMORY:\n{mem_block}")
        return "\n\n".join(sections)

    def _record_loop_memory(
        self,
        prompt: str,
        files_created: list[str],
        files_modified: list[str],
        commands: list[str],
        tests: list[str],
        last_test_result: str,
        large_hotspots: dict[str, int],
    ) -> None:
        """Persist file hotspots and completed task outcomes into workspace episodic memory."""
        ws = str(self.workspace_root)
        try:
            for rel_path, total_lines in large_hotspots.items():
                self.memory_service.record_episode(
                    workspace_root=ws,
                    kind="file_hotspot",
                    title=rel_path,
                    detail=f"Large module ({total_lines} lines); prefer symbol outline or targeted line ranges.",
                    tags=["large_file", "hotspot"],
                    file_paths=[rel_path],
                    confidence=0.95,
                )

            touched = list(dict.fromkeys(files_created + files_modified))
            if touched:
                parts: list[str] = []
                if files_created:
                    parts.append("created: " + ", ".join(files_created[:5]))
                if files_modified:
                    parts.append("modified: " + ", ".join(files_modified[:5]))
                if tests:
                    parts.append(f"tests: {last_test_result}")
                elif commands:
                    parts.append("checks: " + ", ".join(commands[:3]))
                self.memory_service.record_episode(
                    workspace_root=ws,
                    kind="swarm_outcome",
                    title=f"Assistant task: {prompt.strip()[:80]}",
                    detail="; ".join(parts),
                    tags=["tool_loop", "completed"],
                    file_paths=touched,
                    confidence=1.0,
                )
        except Exception as exc:
            logger.debug("Skipping ToolLoop memory persistence: %s", exc)

    def _build_report(
        self,
        summary: str,
        files_created: list[str],
        files_modified: list[str],
        commands: list[str],
        tests: list[str],
        last_test_result: str,
        remaining_issues: str = "None",
    ) -> dict[str, Any]:
        return {
            "summary": (summary or "Completed the requested changes.").strip()[:4000],
            "files_created": files_created,
            "files_modified": files_modified,
            "commands_executed": commands,
            "tests_performed": tests,
            "test_results": last_test_result,
            "remaining_issues": remaining_issues,
            "suggested_next_steps": [],
        }

    async def run_stream(
        self,
        prompt: str,
        session_id: str,
        model: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[str]:
        """Stream one assistant turn: thinking, prose tokens, tool events, usage, then done."""
        provider_id, target_model = self.llm.resolve_target(model=model)
        context_window = get_model_context_window(provider_id, target_model, self.settings.context_window)
        last_warning_level: str | None = None
        yield self._sse("start", {"session_id": session_id, "provider": provider_id, "model": target_model})

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": await self._system_message(prompt)},
        ]
        history = self.session_manager.get_messages(session_id)
        for message in history:
            messages.append({"role": message.role, "content": message.content})
        if not history or history[-1].role != "user" or history[-1].content != prompt:
            messages.append({"role": "user", "content": prompt})

        anchor_count = len(messages)
        if (
            context_window > 0
            and anchor_count > 3
            and estimate_messages_tokens(messages) >= int(context_window * 0.75)
        ):
            messages, anchor_count = _compact_tool_loop_messages(
                messages,
                anchor_count=anchor_count,
                context_window=context_window,
            )

        approval_queue: asyncio.Queue[str] = asyncio.Queue()

        async def notify_approval(request: ApprovalRequest) -> None:
            await approval_queue.put(
                self._sse("approval_required", request.model_dump(mode="json"))
            )
            await approval_queue.put(
                self._sse(
                    "activity",
                    {
                        "phase": "IMPLEMENT",
                        "message": f"Waiting for your approval: {request.operation.value} on "
                        f"{request.relative_path or request.command}",
                    },
                )
            )

        files_created: list[str] = []
        files_modified: list[str] = []
        commands: list[str] = []
        tests: list[str] = []
        last_test_result = "No tests executed"
        failed_checks: dict[str, str] = {}
        large_hotspots: dict[str, int] = {}
        actions_taken = False
        route_announced = False
        final_text = ""
        turn_usage = TokenUsage()
        last_call_sig: str | None = None
        consecutive_sig_count = 0
        sigs_since_last_edit: list[str] = []
        parse_error_counts: dict[str, int] = {}
        consecutive_parse_errors = 0

        for step in range(1, self.max_steps + 1):
            if cancel_event and cancel_event.is_set():
                yield self._sse("error", {"error": "Task cancelled by user."})
                return

            yield self._sse(
                "activity",
                {"phase": "IMPLEMENT", "message": f"Thinking ({target_model}, step {step}/{self.max_steps})..."},
            )

            tool_calls: list[dict[str, Any]] = []
            parts: list[str] = []
            thinking_parts: list[str] = []
            step_usage = TokenUsage()
            step_finish_reason: str | None = None

            try:
                async for delta in self.llm.stream_events(
                    messages,
                    tools=self.tools,
                    model=model,
                    cancel_event=cancel_event,
                    max_tokens=self.settings.num_predict_agent,
                    usage_scope=f"session:{session_id}",
                ):
                    if delta.thinking:
                        thinking_parts.append(delta.thinking)
                        yield self._sse(
                            "thinking",
                            {
                                "phase": "IMPLEMENT",
                                "iteration": step,
                                "thought": "".join(thinking_parts),
                            },
                        )
                    if delta.text:
                        parts.append(delta.text)
                        yield self._sse("token", {"token": delta.text})
                    if delta.tool_calls:
                        tool_calls.extend(delta.tool_calls)
                    if delta.finish_reason:
                        step_finish_reason = delta.finish_reason
                    if delta.usage:
                        step_usage.add(delta.usage)
                        turn_usage.add(delta.usage)
            except Exception as exc:
                logger.exception("Tool-loop generation failed: %s", exc)
                yield self._sse("error", {"error": str(exc)})
                return

            if thinking_parts:
                yield self._sse("thought", {"iteration": step, "thought": "".join(thinking_parts)})

            if step_usage.input_tokens or step_usage.output_tokens:
                yield self._sse("usage", turn_usage.to_dict())

            prompt_tokens = step_usage.input_tokens or estimate_messages_tokens(messages)
            warn = check_context_warning(
                prompt_tokens,
                context_window,
                last_level=last_warning_level,
                model=target_model,
                source="assistant",
            )
            if warn:
                last_warning_level = warn["level"]
                yield self._sse("context_warning", warn)

            text = "".join(parts)
            if text:
                final_text = text

            if not tool_calls:
                self.session_manager.add_message(session_id, "assistant", text or "(no response)")
                if actions_taken:
                    self._record_loop_memory(
                        prompt,
                        files_created,
                        files_modified,
                        commands,
                        tests,
                        last_test_result,
                        large_hotspots,
                    )
                    yield self._sse(
                        "report",
                        self._build_report(
                            final_text, files_created, files_modified, commands, tests, last_test_result
                        ),
                    )
                yield self._sse("done", {"status": "completed", "usage": turn_usage.to_dict()})
                return

            if not route_announced:
                route_announced = True
                yield self._sse("route", {"mode": "agent", "source": "model", "provider": provider_id, "model": target_model})

            valid_calls: list[dict[str, Any]] = []
            tool_observations: list[tuple[str, str, str]] = []
            deferred_errors: list[str] = []
            abort_reason = ""

            for call in tool_calls:
                call_id = str(call.get("id") or "") or f"call_{step}_{len(valid_calls)}"
                function = call.get("function") or {}
                name = str(function.get("name") or "")
                arguments, parse_error = parse_tool_call_args(function.get("arguments") or {}, name)

                yield self._sse(
                    "tool_call",
                    {"iteration": step, "tool": name, "arguments": arguments},
                )

                repeat_warning = ""
                if parse_error:
                    last_call_sig = None
                    consecutive_sig_count = 0
                    target_m = re.search(r"target='([^']+)'", parse_error)
                    err_key = f"{name}:{target_m.group(1) if target_m else ''}"
                    err_count = parse_error_counts.get(err_key, 0) + 1
                    parse_error_counts[err_key] = err_count
                    consecutive_parse_errors += 1
                    extra = ""
                    if err_count >= 2:
                        if name in _FILE_WRITE_TOOLS:
                            extra = (
                                " STOP repeating the same large payload: write a small <1.5 KB initial file "
                                "with `create_file` and add remaining sections in small chunks using `append_file`."
                            )
                        else:
                            extra = " STOP repeating invalid JSON arguments; keep arguments concise and valid JSON."
                    result = ToolResult(
                        success=False,
                        tool_name=name,
                        output="",
                        error=f"Invalid JSON tool arguments for {name}: {parse_error}{extra}",
                    )
                    if (
                        err_count >= _PARSE_ERROR_ABORT_THRESHOLD
                        or consecutive_parse_errors >= _CONSECUTIVE_PARSE_ERROR_ABORT_THRESHOLD
                    ):
                        abort_reason = f"Aborted after repeated JSON parse errors on '{err_key}' ({err_count}x)."
                else:
                    consecutive_parse_errors = 0
                    call_sig = f"{name}:{json.dumps(arguments, sort_keys=True, default=str)}"
                    if call_sig == last_call_sig:
                        consecutive_sig_count += 1
                    else:
                        last_call_sig = call_sig
                        consecutive_sig_count = 1
                    repeat_since_edit = sigs_since_last_edit.count(call_sig)

                    if (
                        consecutive_sig_count >= _DUPLICATE_CALL_ABORT_THRESHOLD
                        or repeat_since_edit >= _DUPLICATE_CALL_ABORT_THRESHOLD
                    ):
                        repeat_n = max(consecutive_sig_count, repeat_since_edit + 1)
                        result = ToolResult(
                            success=False,
                            tool_name=name,
                            output="",
                            error=(
                                f"LOOP DETECTED: Repeated identical call to '{name}' ({repeat_n}x). "
                                "Aborting repeated tool loop."
                            ),
                        )
                        abort_reason = (
                            f"Aborted stuck tool loop on '{name}' after {repeat_n} repeated identical calls."
                        )
                    else:
                        tool_task = asyncio.create_task(
                            self.registry.execute_tool(
                                name,
                                arguments,
                                approval_notifier=notify_approval,
                                cancel_event=cancel_event,
                            )
                        )
                        while not tool_task.done():
                            try:
                                yield await asyncio.wait_for(approval_queue.get(), timeout=0.15)
                            except TimeoutError:
                                continue
                        while not approval_queue.empty():
                            yield await approval_queue.get()

                        result = await tool_task
                        sigs_since_last_edit = (sigs_since_last_edit + [call_sig])[-30:]
                        if result.success:
                            parse_error_counts.clear()
                            if name in _FILE_WRITE_TOOLS:
                                sigs_since_last_edit.clear()
                        if consecutive_sig_count == 2 or repeat_since_edit >= 2:
                            logger.warning(
                                "ToolLoop repeated identical call warning: tool=%s consecutive=%d since_edit=%d",
                                name,
                                consecutive_sig_count,
                                repeat_since_edit + 1,
                            )
                            repeat_warning = (
                                f"\n[WARNING: Repeated identical call to '{name}'. "
                                "Do not repeat identical arguments again or the loop will abort.]"
                            )
                actions_taken = True

                path = str(arguments.get("path") or arguments.get("file_path") or "")
                if result.success:
                    if name == "create_file" and path and path not in files_created:
                        files_created.append(path)
                    elif name in {"write_file", "edit_file", "append_file"} and path:
                        if path not in files_created and path not in files_modified:
                            files_modified.append(path)
                    elif name in {"run_python_file", "install_dependencies"}:
                        commands.append(f"{name}({path or arguments.get('packages', '')})")
                    elif name == "read_file" and path:
                        m_lines = re.search(r"\(Lines\s+\d+-\d+\s+of\s+(\d+)\)", result.output or "")
                        if m_lines and int(m_lines.group(1)) > 400:
                            norm_p = path.strip().replace("\\", "/").lstrip("./")
                            large_hotspots[norm_p] = max(large_hotspots.get(norm_p, 0), int(m_lines.group(1)))

                if name in _CHECK_EXEC_TOOLS and not result.approval_required:
                    tool_kind = str(arguments.get("tool") or ("pytest" if name == "run_tests" else "python")).strip()
                    check_target = str(arguments.get("target") or arguments.get("test_path") or path or ".").strip() or "."
                    check_key = f"{name}:{tool_kind}:{check_target}"
                    if result.success:
                        if name == "run_checks":
                            commands.append(f"{tool_kind}({check_target})")
                        try:
                            target_paths = [check_target] if check_target not in {".", ""} else []
                            self.memory_service.record_episode(
                                workspace_root=str(self.workspace_root),
                                kind="verified_command",
                                title=f"{name}:{tool_kind} {check_target}",
                                detail=f"Verified passing via {name} ({tool_kind}) on {check_target}.",
                                tags=[name, tool_kind, "passed"],
                                file_paths=target_paths,
                                confidence=1.0,
                            )
                            if check_key in failed_checks and (files_created or files_modified):
                                prior_err = failed_checks.pop(check_key)
                                self.memory_service.record_episode(
                                    workspace_root=str(self.workspace_root),
                                    kind="error_fix",
                                    title=f"Resolved {tool_kind} failure on {check_target}",
                                    detail=f"Failure ({prior_err[:140]}) resolved after edits.",
                                    tags=[name, tool_kind, "fixed"],
                                    file_paths=list(dict.fromkeys(files_created + files_modified)),
                                    confidence=1.0,
                                )
                        except Exception as exc:
                            logger.debug("Skipping check memory recording: %s", exc)
                    else:
                        failed_checks[check_key] = (result.error or result.output or "failed").strip()[:200]

                observation = result.output if result.success else (result.error or result.output)
                observation = self._truncate(observation)

                if name == "run_tests":
                    tests.append(str(arguments.get("test_path") or "tests"))
                    last_test_result = (
                        "Passed (exit code 0)" if result.success else f"Failed: {observation[:200]}"
                    )

                if repeat_warning:
                    observation = f"{observation}{repeat_warning}"

                yield self._sse(
                    "tool_result",
                    {
                        "iteration": step,
                        "tool": name,
                        "success": result.success,
                        "output": observation,
                    },
                )
                if parse_error:
                    deferred_errors.append(observation)
                else:
                    valid_calls.append(call)
                    tool_observations.append((call_id, name, observation))

            append_tool_turn_to_history(
                messages,
                text=text,
                thinking_parts=thinking_parts,
                valid_calls=valid_calls,
                tool_observations=tool_observations,
                deferred_errors=deferred_errors,
                finish_reason=step_finish_reason,
            )

            if abort_reason:
                logger.warning("ToolLoop aborting early: %s", abort_reason)
                yield self._sse("error", {"error": abort_reason})
                self.session_manager.add_message(
                    session_id,
                    "assistant",
                    final_text or f"Aborted early: {abort_reason}",
                )
                yield self._sse(
                    "report",
                    self._build_report(
                        final_text or f"Aborted early: {abort_reason}",
                        files_created,
                        files_modified,
                        commands,
                        tests,
                        last_test_result,
                        remaining_issues=abort_reason,
                    ),
                )
                yield self._sse("done", {"status": "failed", "error": abort_reason, "usage": turn_usage.to_dict()})
                return

            if context_window > 0 and (
                estimate_messages_tokens(messages) >= int(context_window * 0.75)
                or (prompt_tokens >= int(context_window * 0.80) and len(messages) > anchor_count + 4)
            ):
                messages, anchor_count = _compact_tool_loop_messages(
                    messages,
                    anchor_count=anchor_count,
                    context_window=context_window,
                )

        # Step limit reached after executing tools: do one clean tool-free summary turn
        if actions_taken and not (cancel_event and cancel_event.is_set()):
            if context_window > 0 and estimate_messages_tokens(messages) >= int(context_window * 0.75):
                messages, anchor_count = _compact_tool_loop_messages(
                    messages,
                    anchor_count=anchor_count,
                    context_window=context_window,
                )
            messages.append({
                "role": "user",
                "content": (
                    "Tool step budget complete. Do NOT call tools. Write the concise final response with "
                    "'## What Was Built' and '## How to Run This Project' based ONLY on the observed tool results above."
                ),
            })
            synth_parts: list[str] = []
            try:
                async for delta in self.llm.stream_events(
                    messages,
                    tools=None,
                    model=model,
                    cancel_event=cancel_event,
                    max_tokens=self.settings.num_predict_agent,
                    usage_scope=f"session:{session_id}",
                ):
                    if delta.text:
                        synth_parts.append(delta.text)
                        yield self._sse("token", {"token": delta.text})
                    if delta.usage:
                        turn_usage.add(delta.usage)
            except Exception as exc:
                logger.debug("ToolLoop final summary fallback: %s", exc)
            if "".join(synth_parts).strip():
                final_text = "".join(synth_parts).strip()

        self.session_manager.add_message(
            session_id,
            "assistant",
            final_text or "Completed tool execution.",
        )
        if actions_taken and not (cancel_event and cancel_event.is_set()):
            self._record_loop_memory(
                prompt,
                files_created,
                files_modified,
                commands,
                tests,
                last_test_result,
                large_hotspots,
            )
        yield self._sse(
            "report",
            self._build_report(
                final_text,
                files_created,
                files_modified,
                commands,
                tests,
                last_test_result,
                remaining_issues="None" if final_text else "Reached the tool-step limit before finishing.",
            ),
        )
        yield self._sse("done", {"status": "completed", "usage": turn_usage.to_dict()})
