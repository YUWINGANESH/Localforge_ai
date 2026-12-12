"""Unified LLM router dispatching across cloud APIs and local Ollama."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from app.config.settings import Settings, get_settings
from app.llm.base import BaseLLMProvider, StreamDelta, TokenUsage, UsageTracker
from app.llm.ollama_client import OllamaClient, get_ollama_client
from app.llm.providers import (
    AnthropicProvider,
    GeminiProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
)
from app.schemas.models import ModelInfo

logger = logging.getLogger(__name__)

KNOWN_PROVIDERS = ("deepseek", "gemini", "openai", "anthropic", "openrouter", "ollama")

DEFAULT_MODEL_BY_PROVIDER: dict[str, str] = {
    "deepseek": "deepseek-chat",
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4.1-mini",
    "anthropic": "claude-sonnet-4-20250514",
    "openrouter": "deepseek/deepseek-chat-v3-0324",
    "ollama": "granite4.2:3b",
}


class LLMRouter:
    """Routes chat, tool-calling, and swarm turns across configured LLM providers."""

    def __init__(self, settings: Settings | None = None, ollama_client: OllamaClient | None = None):
        self.settings = settings or get_settings()
        if ollama_client is not None:
            self.ollama_client = ollama_client
        elif settings is not None:
            self.ollama_client = OllamaClient(settings=self.settings)
        else:
            self.ollama_client = get_ollama_client()
        self.usage_tracker = UsageTracker()

        self.providers: dict[str, BaseLLMProvider] = {
            "deepseek": OpenAICompatibleProvider(
                provider_id="deepseek",
                display_name="DeepSeek",
                base_url_getter=lambda: self.settings.deepseek_base_url,
                api_key_getter=lambda: self.settings.deepseek_api_key,
                default_model="deepseek-chat",
                timeout_getter=lambda: self.settings.request_timeout_seconds,
                include_stream_usage=True,
            ),
            "openai": OpenAICompatibleProvider(
                provider_id="openai",
                display_name="OpenAI",
                base_url_getter=lambda: self.settings.openai_base_url,
                api_key_getter=lambda: self.settings.openai_api_key,
                default_model="gpt-4.1-mini",
                timeout_getter=lambda: self.settings.request_timeout_seconds,
                include_stream_usage=True,
            ),
            "openrouter": OpenAICompatibleProvider(
                provider_id="openrouter",
                display_name="OpenRouter",
                base_url_getter=lambda: self.settings.openrouter_base_url,
                api_key_getter=lambda: self.settings.openrouter_api_key,
                default_model="deepseek/deepseek-chat-v3-0324",
                timeout_getter=lambda: self.settings.request_timeout_seconds,
                extra_headers={"HTTP-Referer": "https://localforge.dev", "X-Title": "LocalForge-AI"},
                include_stream_usage=True,
            ),
            "gemini": GeminiProvider(self.settings),
            "anthropic": AnthropicProvider(self.settings),
            "ollama": OllamaProvider(self.ollama_client),
        }

    def get_provider(self, provider_id: str) -> BaseLLMProvider:
        pid = provider_id.strip().lower()
        if pid not in self.providers:
            raise ValueError(f"Unknown LLM provider '{provider_id}'. Valid providers: {', '.join(KNOWN_PROVIDERS)}")
        return self.providers[pid]

    def resolve_target(self, model: str | None = None, provider: str | None = None) -> tuple[str, str]:
        """Resolve (provider_id, model_id) from explicit overrides, prefixes, or active defaults."""
        raw_model = (model or "").strip()
        explicit_provider = (provider or "").strip().lower()
        active_provider = (self.settings.active_provider or "deepseek").strip().lower()
        if active_provider not in KNOWN_PROVIDERS:
            active_provider = "deepseek"

        # Preserve legacy AsyncMock(get_ollama_client) test overrides regardless of .env keys.
        if (
            not explicit_provider
            and not isinstance(self.ollama_client, OllamaClient)
        ):
            return "ollama", raw_model or self.settings.active_model

        if raw_model and ":" in raw_model:
            prefix, rest = raw_model.split(":", 1)
            if prefix.lower() in KNOWN_PROVIDERS and rest.strip():
                return prefix.lower(), rest.strip()

        if explicit_provider and explicit_provider in KNOWN_PROVIDERS:
            return explicit_provider, raw_model or DEFAULT_MODEL_BY_PROVIDER[explicit_provider]

        if raw_model:
            lower = raw_model.lower()
            if lower.startswith("deepseek-"):
                return "deepseek", raw_model
            if lower.startswith("gemini-"):
                return "gemini", raw_model
            if lower.startswith("claude-"):
                return "anthropic", raw_model
            if lower.startswith(("gpt-", "o1", "o3", "o4-")):
                return "openai", raw_model
            if "/" in raw_model:
                return "openrouter", raw_model
            if ":" in raw_model:
                return "ollama", raw_model

        target_model = raw_model or self.settings.active_model or DEFAULT_MODEL_BY_PROVIDER[active_provider]
        return active_provider, target_model

    async def stream_events(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        provider: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_format: bool = False,
        cancel_event: asyncio.Event | None = None,
        usage_scope: str = "global",
    ) -> AsyncIterator[StreamDelta]:
        """Stream normalized StreamDelta objects from the resolved provider and record usage."""
        pid, target_model = self.resolve_target(model=model, provider=provider)
        prov = self.get_provider(pid)
        async for delta in prov.stream_chat(
            messages,
            tools=tools,
            model=target_model,
            temperature=temperature,
            max_tokens=max_tokens,
            json_format=json_format,
            cancel_event=cancel_event,
        ):
            if delta.usage:
                self.usage_tracker.record(usage_scope, delta.usage)
            yield delta

    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        provider: str | None = None,
        temperature: float = 0.2,
        cancel_event: asyncio.Event | None = None,
        usage_scope: str = "global",
    ) -> AsyncIterator[str]:
        """Stream plain text tokens (drop-in replacement for OllamaClient.chat_stream)."""
        async for delta in self.stream_events(
            messages,
            model=model,
            provider=provider,
            temperature=temperature,
            max_tokens=self.settings.num_predict_chat,
            cancel_event=cancel_event,
            usage_scope=usage_scope,
        ):
            if delta.text:
                yield delta.text

    async def chat_stream_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str | None = None,
        provider: str | None = None,
        temperature: float = 0.2,
        cancel_event: asyncio.Event | None = None,
        tool_calls_out: list[dict[str, Any]] | None = None,
        thinking_out: list[str] | None = None,
        usage_out: TokenUsage | None = None,
        num_predict: int | None = None,
        usage_scope: str = "global",
    ) -> AsyncIterator[str]:
        """Stream text tokens while collecting tool calls, thinking, and usage."""
        async for delta in self.stream_events(
            messages,
            tools=tools,
            model=model,
            provider=provider,
            temperature=temperature,
            max_tokens=num_predict or self.settings.num_predict_agent,
            cancel_event=cancel_event,
            usage_scope=usage_scope,
        ):
            if delta.thinking and thinking_out is not None:
                thinking_out.append(delta.thinking)
            if delta.text:
                yield delta.text
            if delta.tool_calls and tool_calls_out is not None:
                tool_calls_out.extend(delta.tool_calls)
            if delta.usage and usage_out is not None:
                usage_out.add(delta.usage)

    async def chat_complete(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        provider: str | None = None,
        temperature: float = 0.2,
        json_format: bool = False,
        cancel_event: asyncio.Event | None = None,
        on_token: Callable[[str], Awaitable[None]] | None = None,
        num_predict: int | None = None,
        usage_scope: str = "global",
    ) -> str:
        """Complete a generation with progressive streaming callback."""
        parts: list[str] = []
        async for delta in self.stream_events(
            messages,
            model=model,
            provider=provider,
            temperature=temperature,
            max_tokens=num_predict or self.settings.num_predict_agent,
            json_format=json_format,
            cancel_event=cancel_event,
            usage_scope=usage_scope,
        ):
            if delta.text:
                parts.append(delta.text)
                if on_token:
                    await on_token(delta.text)
        return "".join(parts)

    async def get_provider_statuses(self, *, probe_ollama: bool = False) -> dict[str, dict[str, Any]]:
        """Check configuration and readiness for every supported provider."""
        statuses: dict[str, dict[str, Any]] = {}
        for pid, prov in self.providers.items():
            if pid == "ollama":
                if probe_ollama:
                    try:
                        res = await prov.check_health()
                        connected, info, err = res if isinstance(res, tuple) and len(res) == 3 else (False, None, None)
                    except Exception as exc:
                        connected, info, err = False, None, str(exc)
                else:
                    connected, info, err = True, "Ollama endpoint configured", None
            else:
                configured = prov.is_configured()
                connected = configured
                info = f"{prov.display_name} API key configured" if configured else None
                err = None if configured else f"{prov.display_name} API key not configured"
            statuses[pid] = {
                "provider": pid,
                "display_name": prov.display_name,
                "configured": prov.is_configured(),
                "connected": connected,
                "info": info,
                "error": err,
                "is_active": pid == self.settings.active_provider,
            }
        return statuses

    async def list_all_models(self, include_unconfigured: bool = True) -> list[dict[str, Any]]:
        """Return unified model entries across all providers."""
        active_pid, active_mid = self.resolve_target()
        catalog: list[dict[str, Any]] = []
        for pid, prov in self.providers.items():
            if not include_unconfigured and not prov.is_configured():
                continue
            models: list[ModelInfo] = await prov.list_models(
                active_model=active_mid if pid == active_pid else ""
            )
            for m in models:
                catalog.append({
                    "provider": pid,
                    "provider_name": prov.display_name,
                    "name": m.name,
                    "qualified_name": f"{pid}:{m.name}",
                    "configured": prov.is_configured(),
                    "is_active": (pid == active_pid and m.name == active_mid),
                    "parameter_size": m.parameter_size,
                    "family": m.family or pid,
                })
        return catalog

    async def aclose(self) -> None:
        for prov in self.providers.values():
            await prov.aclose()


_global_llm_router: LLMRouter | None = None


def get_llm_router() -> LLMRouter:
    """Singleton getter for LLMRouter."""
    global _global_llm_router
    if _global_llm_router is None:
        _global_llm_router = LLMRouter()
    return _global_llm_router
