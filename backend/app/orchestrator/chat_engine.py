"""Shared plain-chat pipeline used by /api/chat."""
import json
import logging
from collections.abc import AsyncIterator

from fastapi.concurrency import run_in_threadpool

from app.config.settings import Settings
from app.context.context_builder import CompactContextBuilder
from app.llm.base import TokenUsage
from app.llm.ollama_client import OllamaClient
from app.llm.router import LLMRouter
from app.memory.project_memory import MemoryService
from app.memory.session_manager import SessionManager

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "You are LocalForge-AI 3.0, an expert software engineering assistant running inside "
    "the user's VS Code workspace. You assist with coding, debugging, architecture, and tests. "
    "Always provide precise, runnable code, clear explanations, and maintain software quality. "
    "Workspace context and a file listing are provided automatically: never reply that you cannot "
    "access the user's files or project."
)


class ChatEngine:
    """Builds compact context and streams a plain chat completion as SSE events."""

    def __init__(
        self,
        settings: Settings,
        ollama_client: OllamaClient | None,
        session_manager: SessionManager,
        llm_router: LLMRouter | None = None,
        memory_service: MemoryService | None = None,
    ):
        self.settings = settings
        self.ollama = ollama_client
        self.llm = llm_router or LLMRouter(settings=settings, ollama_client=ollama_client)
        self.session_manager = session_manager
        self.memory_service = (
            memory_service if memory_service is not None else MemoryService(store=session_manager.store)
        )

    async def prepare_messages(
        self,
        session_id: str,
        user_prompt: str,
        system_prompt: str | None = None,
    ) -> list[dict[str, str]]:
        """Build the system prompt + workspace context + session history."""
        effective_system = system_prompt or DEFAULT_SYSTEM_PROMPT

        try:
            builder = CompactContextBuilder(
                self.settings.get_effective_workspace(),
                self.settings.workspace_scan_cache_seconds,
            )
            compact_ctx = await run_in_threadpool(
                builder.build_context,
                user_prompt,
                self.settings.chat_context_tokens,
            )
            if compact_ctx.context_text:
                effective_system = f"{effective_system}\n\n[LOCAL WORKSPACE CONTEXT]\n{compact_ctx.context_text}"
        except Exception as exc:
            logger.warning("Could not build workspace context: %s", exc)

        try:
            mem_block = self.memory_service.get_compact_prompt_memory(
                str(self.settings.get_effective_workspace()),
                user_prompt,
            )
            if mem_block:
                effective_system = f"{effective_system}\n\n[PROJECT MEMORY]\n{mem_block}"
        except Exception as exc:
            logger.warning("Could not load project memory for chat: %s", exc)

        formatted: list[dict[str, str]] = [{"role": "system", "content": effective_system}]
        for message in self.session_manager.get_messages(session_id):
            formatted.append({"role": message.role, "content": message.content})
        return formatted

    async def stream_sse(
        self,
        session_id: str,
        user_prompt: str,
        model: str | None = None,
        cancel_event=None,
        system_prompt: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield `start`/`thinking`/`token`/`usage`/`done` (or `error`) SSE frames for a chat turn."""
        provider_id, target_model = self.llm.resolve_target(model=model)
        formatted = await self.prepare_messages(session_id, user_prompt, system_prompt)

        collected: list[str] = []
        thinking_parts: list[str] = []
        usage = TokenUsage()
        try:
            yield f"event: start\ndata: {json.dumps({'session_id': session_id, 'provider': provider_id, 'model': target_model})}\n\n"

            async for delta in self.llm.stream_events(
                messages=formatted,
                model=target_model,
                provider=provider_id,
                max_tokens=self.settings.num_predict_chat,
                cancel_event=cancel_event,
                usage_scope=f"session:{session_id}",
            ):
                if delta.thinking:
                    thinking_parts.append(delta.thinking)
                    yield f"event: thinking\ndata: {json.dumps({'phase': 'CHAT', 'iteration': 'chat', 'thought': ''.join(thinking_parts)})}\n\n"
                if delta.text:
                    collected.append(delta.text)
                    yield f"event: token\ndata: {json.dumps({'token': delta.text})}\n\n"
                if delta.usage:
                    usage.add(delta.usage)

            if thinking_parts:
                yield f"event: thought\ndata: {json.dumps({'iteration': 'chat', 'thought': ''.join(thinking_parts)})}\n\n"

            complete_text = "".join(collected)
            self.session_manager.add_message(session_id, "assistant", complete_text)
            yield f"event: done\ndata: {json.dumps({'session_id': session_id, 'full_text': complete_text, 'usage': usage.to_dict()})}\n\n"

        except Exception as exc:
            logger.exception("Error during chat stream for session %s: %s", session_id, exc)
            yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"
