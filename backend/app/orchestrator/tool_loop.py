"""Model-driven tool-calling loop powered by the multi-provider LLMRouter."""
import asyncio
import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from app.config.settings import Settings
from app.context.context_builder import CompactContextBuilder
from app.llm.base import TokenUsage
from app.llm.ollama_client import OllamaClient
from app.llm.router import LLMRouter
from app.memory.session_manager import SessionManager
from app.orchestrator.tool_helpers import append_tool_turn_to_history, parse_tool_call_args
from app.schemas.approval import ApprovalRequest
from app.tools.registry import ToolRegistry, ToolResult

logger = logging.getLogger(__name__)

MAX_TOOL_STEPS = 12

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
    ):
        self.workspace_root = workspace_root.resolve()
        self.ollama = ollama_client
        self.llm = llm_router or LLMRouter(settings=settings, ollama_client=ollama_client)
        self.registry = registry
        self.settings = settings
        self.session_manager = session_manager
        self.max_steps = max(1, max_steps)
        self.tools = registry.get_ollama_tools()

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

        if context_text:
            return f"{TOOL_SYSTEM_PROMPT}\n\nWORKSPACE CONTEXT:\n{context_text}"
        return TOOL_SYSTEM_PROMPT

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
        yield self._sse("start", {"session_id": session_id, "provider": provider_id, "model": target_model})

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": await self._system_message(prompt)},
        ]
        history = self.session_manager.get_messages(session_id)
        for message in history:
            messages.append({"role": message.role, "content": message.content})
        if not history or history[-1].role != "user" or history[-1].content != prompt:
            messages.append({"role": "user", "content": prompt})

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
        actions_taken = False
        route_announced = False
        final_text = ""
        turn_usage = TokenUsage()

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

            text = "".join(parts)
            if text:
                final_text = text

            if not tool_calls:
                self.session_manager.add_message(session_id, "assistant", text or "(no response)")
                if actions_taken:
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

            for call in tool_calls:
                call_id = str(call.get("id") or "") or f"call_{step}_{len(valid_calls)}"
                function = call.get("function") or {}
                name = str(function.get("name") or "")
                arguments, parse_error = parse_tool_call_args(function.get("arguments") or {}, name)

                yield self._sse(
                    "tool_call",
                    {"iteration": step, "tool": name, "arguments": arguments},
                )

                if parse_error:
                    result = ToolResult(
                        success=False,
                        tool_name=name,
                        output="",
                        error=f"Invalid JSON tool arguments for {name}: {parse_error}",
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

                observation = result.output if result.success else (result.error or result.output)
                observation = self._truncate(observation)

                if name == "run_tests":
                    tests.append(str(arguments.get("test_path") or "tests"))
                    last_test_result = (
                        "Passed (exit code 0)" if result.success else f"Failed: {observation[:200]}"
                    )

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

        # Step limit reached after executing tools: do one clean tool-free summary turn
        if actions_taken and not (cancel_event and cancel_event.is_set()):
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
