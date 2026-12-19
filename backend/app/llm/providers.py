"""Concrete cloud and local LLM provider implementations."""
from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from typing import Any

import httpx

from app.config.settings import Settings
from app.llm.base import (
    BaseLLMProvider,
    LLMAuthenticationError,
    LLMConnectionError,
    LLMError,
    LLMRateLimitError,
    LLMTimeoutError,
    ModelSpec,
    StreamDelta,
    TokenUsage,
    retry_with_backoff,
)
from app.llm.ollama_client import OllamaClient, OllamaClientError, OllamaConnectionError, OllamaTimeoutError
from app.schemas.models import ModelInfo

logger = logging.getLogger(__name__)

# Curated model catalog with context windows, capabilities, and USD pricing per 1M tokens.
CLOUD_MODEL_CATALOG: dict[str, list[ModelSpec]] = {
    "deepseek": [
        ModelSpec(
            id="deepseek-chat",
            provider="deepseek",
            display_name="DeepSeek Chat (V3)",
            context_window=1000000,
            supports_tools=True,
            supports_thinking=False,
            input_cost_per_1m=0.27,
            output_cost_per_1m=1.10,
            cache_hit_cost_per_1m=0.027,
        ),
        ModelSpec(
            id="deepseek-reasoner",
            provider="deepseek",
            display_name="DeepSeek Reasoner (R1)",
            context_window=1000000,
            supports_tools=True,
            supports_thinking=True,
            input_cost_per_1m=0.55,
            output_cost_per_1m=2.19,
            cache_hit_cost_per_1m=0.055,
        ),
    ],
    "gemini": [
        ModelSpec(
            id="gemini-2.5-flash",
            provider="gemini",
            display_name="Gemini 2.5 Flash",
            context_window=1048576,
            supports_tools=True,
            supports_thinking=True,
            input_cost_per_1m=0.15,
            output_cost_per_1m=0.60,
        ),
        ModelSpec(
            id="gemini-2.5-pro",
            provider="gemini",
            display_name="Gemini 2.5 Pro",
            context_window=1048576,
            supports_tools=True,
            supports_thinking=True,
            input_cost_per_1m=1.25,
            output_cost_per_1m=10.00,
        ),
        ModelSpec(
            id="gemini-2.0-flash",
            provider="gemini",
            display_name="Gemini 2.0 Flash",
            context_window=1048576,
            supports_tools=True,
            supports_thinking=False,
            input_cost_per_1m=0.10,
            output_cost_per_1m=0.40,
        ),
    ],
    "openai": [
        ModelSpec(
            id="gpt-4.1",
            provider="openai",
            display_name="GPT-4.1",
            context_window=1047576,
            supports_tools=True,
            supports_thinking=False,
            input_cost_per_1m=2.00,
            output_cost_per_1m=8.00,
        ),
        ModelSpec(
            id="gpt-4.1-mini",
            provider="openai",
            display_name="GPT-4.1 Mini",
            context_window=1047576,
            supports_tools=True,
            supports_thinking=False,
            input_cost_per_1m=0.40,
            output_cost_per_1m=1.60,
        ),
        ModelSpec(
            id="o4-mini",
            provider="openai",
            display_name="o4-mini",
            context_window=200000,
            supports_tools=True,
            supports_thinking=True,
            input_cost_per_1m=1.10,
            output_cost_per_1m=4.40,
        ),
    ],
    "anthropic": [
        ModelSpec(
            id="claude-sonnet-4-20250514",
            provider="anthropic",
            display_name="Claude Sonnet 4",
            context_window=200000,
            supports_tools=True,
            supports_thinking=True,
            input_cost_per_1m=3.00,
            output_cost_per_1m=15.00,
        ),
        ModelSpec(
            id="claude-3-7-sonnet-latest",
            provider="anthropic",
            display_name="Claude 3.7 Sonnet",
            context_window=200000,
            supports_tools=True,
            supports_thinking=True,
            input_cost_per_1m=3.00,
            output_cost_per_1m=15.00,
        ),
        ModelSpec(
            id="claude-3-5-haiku-latest",
            provider="anthropic",
            display_name="Claude 3.5 Haiku",
            context_window=200000,
            supports_tools=True,
            supports_thinking=False,
            input_cost_per_1m=0.80,
            output_cost_per_1m=4.00,
        ),
    ],
    "openrouter": [
        ModelSpec(
            id="deepseek/deepseek-chat-v3-0324",
            provider="openrouter",
            display_name="DeepSeek V3 (OpenRouter)",
            context_window=128000,
            supports_tools=True,
            supports_thinking=False,
            input_cost_per_1m=0.30,
            output_cost_per_1m=1.10,
        ),
        ModelSpec(
            id="anthropic/claude-sonnet-4",
            provider="openrouter",
            display_name="Claude Sonnet 4 (OpenRouter)",
            context_window=200000,
            supports_tools=True,
            supports_thinking=True,
            input_cost_per_1m=3.00,
            output_cost_per_1m=15.00,
        ),
        ModelSpec(
            id="google/gemini-2.5-flash",
            provider="openrouter",
            display_name="Gemini 2.5 Flash (OpenRouter)",
            context_window=1048576,
            supports_tools=True,
            supports_thinking=True,
            input_cost_per_1m=0.15,
            output_cost_per_1m=0.60,
        ),
        ModelSpec(
            id="openai/gpt-4.1-mini",
            provider="openrouter",
            display_name="GPT-4.1 Mini (OpenRouter)",
            context_window=1047576,
            supports_tools=True,
            supports_thinking=False,
            input_cost_per_1m=0.40,
            output_cost_per_1m=1.60,
        ),
    ],
}


def find_model_spec(provider: str, model: str) -> ModelSpec | None:
    """Return catalog spec if known, else None."""
    for spec in CLOUD_MODEL_CATALOG.get(provider, []):
        if spec.id == model:
            return spec
    return None


def get_model_context_window(provider: str, model: str, fallback: int = 1000000) -> int:
    """Return the context window for a catalogued model, falling back cleanly for Ollama vs cloud models."""
    pid = (provider or "").strip().lower()
    mid = (model or "").strip()
    if pid and mid:
        spec = find_model_spec(pid, mid)
        if spec is not None:
            return spec.context_window
    if not pid and mid:
        for specs in CLOUD_MODEL_CATALOG.values():
            for spec in specs:
                if spec.id == mid:
                    return spec.context_window
    if pid == "ollama" or (not pid and ":" in mid):
        return fallback
    lower_mid = mid.lower()
    if pid == "deepseek" or lower_mid.startswith("deepseek-"):
        return 1000000
    if pid == "gemini" or lower_mid.startswith("gemini-"):
        return 1048576
    if pid in CLOUD_MODEL_CATALOG and CLOUD_MODEL_CATALOG[pid]:
        return CLOUD_MODEL_CATALOG[pid][0].context_window
    return fallback


def _raise_for_http_status(provider: str, status_code: int, body_text: str, headers: httpx.Headers | None = None) -> None:
    """Translate HTTP error statuses into typed LLMError exceptions."""
    snippet = body_text[:400]
    if status_code in (401, 403):
        raise LLMAuthenticationError(
            f"{provider} authentication failed (HTTP {status_code}). Check your API key.",
            provider=provider,
            status_code=status_code,
        )
    if status_code == 429:
        retry_after: float | None = None
        if headers and "retry-after" in headers:
            try:
                retry_after = float(headers["retry-after"])
            except ValueError:
                retry_after = None
        raise LLMRateLimitError(
            f"{provider} rate limit exceeded (HTTP 429): {snippet}",
            provider=provider,
            retry_after=retry_after,
        )
    retryable = status_code in (500, 502, 503, 504)
    raise LLMError(
        f"{provider} returned HTTP {status_code}: {snippet}",
        provider=provider,
        status_code=status_code,
        retryable=retryable,
    )


def _extract_target_hint(raw_arguments: str) -> str:
    match = re.search(r'"(?:path|file_path|name)"\s*:\s*"([^"\\]{1,120})"', raw_arguments)
    return f" (target='{match.group(1)}')" if match else ""


def _sanitize_args_for_history(args: Any) -> Any:
    """Never feed synthetic _json_parse_error markers back to the LLM as past tool arguments."""
    if isinstance(args, str):
        try:
            parsed = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            return {}
        args = parsed
    if isinstance(args, dict) and "_json_parse_error" in args:
        return {}
    return args


def _normalize_tool_call(name: str, arguments: Any, call_id: str | None = None) -> dict[str, Any]:
    """Build a standard tool-call structure shared by ToolLoop, Swarm, and providers."""
    if isinstance(arguments, str):
        try:
            parsed_args = json.loads(arguments) if arguments.strip() else {}
            if not isinstance(parsed_args, dict):
                parsed_args = {
                    "_json_parse_error": (
                        f"Tool call '{name}' arguments must be a JSON object, got {type(parsed_args).__name__}."
                    )
                }
        except json.JSONDecodeError as exc:
            hint = _extract_target_hint(arguments)
            if name in {"create_file", "write_file", "edit_file", "append_file"}:
                guidance = (
                    "Create a small initial file (<2 KB) with `create_file` and add the rest in small chunks with `append_file`."
                )
            else:
                guidance = "Keep arguments concise so JSON fits cleanly."
            parsed_args = {
                "_json_parse_error": (
                    f"Tool call '{name}'{hint} arguments were truncated or invalid JSON ({exc}). {guidance}"
                )
            }
    elif isinstance(arguments, dict):
        parsed_args = arguments
    else:
        parsed_args = {}

    return {
        "id": call_id or f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": parsed_args,
        },
    }


class _PooledHTTPMixin:
    """Shared pooled httpx.AsyncClient lifecycle helper."""

    def __init__(self, timeout_getter: Callable[[], float]):
        self._timeout_getter = timeout_getter
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self._timeout_getter())
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            with suppress(RuntimeError):
                await self._client.aclose()
        self._client = None


class OpenAICompatibleProvider(_PooledHTTPMixin, BaseLLMProvider):
    """Unified provider for DeepSeek, OpenAI, OpenRouter, and compatible endpoints."""

    def __init__(
        self,
        *,
        provider_id: str,
        display_name: str,
        base_url_getter: Callable[[], str],
        api_key_getter: Callable[[], str],
        default_model: str,
        timeout_getter: Callable[[], float],
        extra_headers: dict[str, str] | None = None,
        include_stream_usage: bool = True,
    ):
        super().__init__(timeout_getter)
        self.provider_id = provider_id
        self.display_name = display_name
        self._base_url_getter = base_url_getter
        self._api_key_getter = api_key_getter
        self.default_model = default_model
        self._extra_headers = extra_headers or {}
        self._include_stream_usage = include_stream_usage

    def is_configured(self) -> bool:
        return bool(self._api_key_getter().strip())

    def _headers(self) -> dict[str, str]:
        api_key = self._api_key_getter().strip()
        if not api_key:
            raise LLMAuthenticationError(
                f"{self.display_name} API key is not configured. Set it in Settings or .env.",
                provider=self.provider_id,
            )
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        headers.update(self._extra_headers)
        return headers

    def _endpoint(self, path: str) -> str:
        return f"{self._base_url_getter().rstrip('/')}{path}"

    async def check_health(self) -> tuple[bool, str | None, str | None]:
        if not self.is_configured():
            return False, None, f"{self.display_name} API key not configured."
        return True, f"{self.display_name} ready", None

    async def list_models(self, active_model: str = "") -> list[ModelInfo]:
        specs = CLOUD_MODEL_CATALOG.get(self.provider_id, [])
        models = [
            ModelInfo(
                name=spec.id,
                family=self.provider_id,
                parameter_size=f"{spec.context_window // 1000}k ctx",
                is_active=(spec.id == active_model),
            )
            for spec in specs
        ]
        if active_model and all(m.name != active_model for m in models):
            models.insert(0, ModelInfo(name=active_model, family=self.provider_id, is_active=True))
        return models

    @staticmethod
    def _format_messages(messages: list[dict[str, Any]], model_name: str) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        is_reasoner = "reasoner" in (model_name or "").lower()
        for msg in messages:
            role = msg.get("role", "user")
            out: dict[str, Any] = {"role": role, "content": msg.get("content") or ""}
            if role == "assistant" and msg.get("tool_calls"):
                tc_list = []
                for idx, tc in enumerate(msg["tool_calls"]):
                    fn = tc.get("function") or {}
                    args = _sanitize_args_for_history(fn.get("arguments", {}))
                    args_str = args if isinstance(args, str) else json.dumps(args)
                    tc_list.append({
                        "id": tc.get("id") or f"call_{idx}",
                        "type": "function",
                        "function": {"name": fn.get("name", ""), "arguments": args_str},
                    })
                out["tool_calls"] = tc_list
                if is_reasoner:
                    rc = msg.get("reasoning_content")
                    out["reasoning_content"] = "" if rc is None else rc
                if not out["content"]:
                    out["content"] = None
            elif role == "tool":
                out["tool_call_id"] = msg.get("tool_call_id") or "call_0"
                if msg.get("name"):
                    out["name"] = msg["name"]
            formatted.append(out)
        return formatted

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_format: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamDelta]:
        target_model = model or self.default_model
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": self._format_messages(messages, target_model),
            "stream": True,
        }
        # Reasoning models like o4-mini or deepseek-reasoner may ignore/reject custom temperature; pass safely for standard models
        if "o4-" not in target_model and "o3-" not in target_model and "o1" not in target_model:
            payload["temperature"] = temperature
        if max_tokens:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        elif json_format:
            payload["response_format"] = {"type": "json_object"}
        if self._include_stream_usage:
            payload["stream_options"] = {"include_usage": True}

        headers = self._headers()
        url = self._endpoint("/chat/completions")
        client = self._get_client()
        spec = find_model_spec(self.provider_id, target_model)

        async def _open_stream():
            req = client.build_request("POST", url, json=payload, headers=headers, timeout=self._timeout_getter())
            resp = await client.send(req, stream=True)
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                await resp.aclose()
                _raise_for_http_status(self.provider_id, resp.status_code, body, resp.headers)
            return resp

        try:
            response = await retry_with_backoff(_open_stream, cancel_event=cancel_event)
        except httpx.ConnectError as exc:
            raise LLMConnectionError(f"Cannot connect to {self.display_name}: {exc}", provider=self.provider_id, retryable=True) from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"{self.display_name} request timed out.", provider=self.provider_id, retryable=True) from exc

        partial_calls: dict[int, dict[str, Any]] = {}
        final_usage: TokenUsage | None = None
        finish_reason: str | None = None

        try:
            async for line in response.aiter_lines():
                if cancel_event and cancel_event.is_set():
                    break
                if not line:
                    continue
                if line.startswith("data: "):
                    data_str = line[6:].strip()
                elif line.startswith("{"):
                    data_str = line.strip()
                else:
                    continue

                if data_str == "[DONE]":
                    break

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if chunk.get("usage"):
                    u = chunk["usage"]
                    in_tok = int(u.get("prompt_tokens") or 0)
                    out_tok = int(u.get("completion_tokens") or 0)
                    details = u.get("completion_tokens_details") or {}
                    in_details = u.get("prompt_tokens_details") or {}
                    reas_tok = int(details.get("reasoning_tokens") or 0)
                    cache_hit = int(u.get("prompt_cache_hit_tokens") or in_details.get("cached_tokens") or 0)
                    cost = spec.estimate_cost(in_tok, out_tok, cache_hit_tokens=cache_hit) if spec else 0.0
                    final_usage = TokenUsage(
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        reasoning_tokens=reas_tok,
                        cache_hit_tokens=cache_hit,
                        cost_usd=cost,
                    )

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]

                delta = choice.get("delta") or {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                text = delta.get("content") or ""

                for tc_delta in delta.get("tool_calls") or []:
                    idx = int(tc_delta.get("index", 0))
                    entry = partial_calls.setdefault(idx, {"id": tc_delta.get("id") or "", "name": "", "arguments": ""})
                    if tc_delta.get("id"):
                        entry["id"] = tc_delta["id"]
                    fn = tc_delta.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["arguments"] += fn["arguments"]

                if reasoning or text:
                    yield StreamDelta(text=text, thinking=reasoning)
        finally:
            await response.aclose()

        completed_calls = [
            _normalize_tool_call(item["name"], item["arguments"], item["id"] or None)
            for _, item in sorted(partial_calls.items())
            if item["name"]
        ]
        if completed_calls or final_usage or finish_reason:
            yield StreamDelta(tool_calls=completed_calls, usage=final_usage, finish_reason=finish_reason)


class GeminiProvider(_PooledHTTPMixin, BaseLLMProvider):
    """Native Google Gemini REST API provider with streaming, thinking, and function calling."""

    provider_id = "gemini"
    display_name = "Google Gemini"

    def __init__(self, settings: Settings):
        super().__init__(lambda: settings.request_timeout_seconds)
        self.settings = settings

    def is_configured(self) -> bool:
        return bool(self.settings.gemini_api_key.strip())

    async def check_health(self) -> tuple[bool, str | None, str | None]:
        if not self.is_configured():
            return False, None, "Gemini API key not configured."
        return True, "Gemini API ready", None

    async def list_models(self, active_model: str = "") -> list[ModelInfo]:
        specs = CLOUD_MODEL_CATALOG["gemini"]
        models = [
            ModelInfo(
                name=spec.id,
                family="gemini",
                parameter_size=f"{spec.context_window // 1000}k ctx",
                is_active=(spec.id == active_model),
            )
            for spec in specs
        ]
        if active_model and all(m.name != active_model for m in models):
            models.insert(0, ModelInfo(name=active_model, family="gemini", is_active=True))
        return models

    @staticmethod
    def _convert_messages(messages: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content") or ""
            if role == "system":
                if content:
                    system_parts.append({"text": str(content)})
                continue
            if role == "assistant":
                parts: list[dict[str, Any]] = []
                if content:
                    parts.append({"text": str(content)})
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    args = _sanitize_args_for_history(fn.get("arguments") or {})
                    if not isinstance(args, dict):
                        args = {}
                    parts.append({"functionCall": {"name": fn.get("name", ""), "args": args}})
                if parts:
                    contents.append({"role": "model", "parts": parts})
                continue
            if role == "tool":
                fn_name = msg.get("name") or "tool"
                contents.append({
                    "role": "user",
                    "parts": [{
                        "functionResponse": {
                            "name": fn_name,
                            "response": {"result": str(content)},
                        }
                    }],
                })
                continue
            contents.append({"role": "user", "parts": [{"text": str(content)}]})

        system_inst = {"parts": system_parts} if system_parts else None
        return system_inst, contents

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if not tools:
            return None
        decls = []
        for tool in tools:
            fn = tool.get("function") or {}
            params = fn.get("parameters") or {"type": "object", "properties": {}}
            decls.append({
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "parameters": params,
            })
        return [{"functionDeclarations": decls}]

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_format: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamDelta]:
        api_key = self.settings.gemini_api_key.strip()
        if not api_key:
            raise LLMAuthenticationError("Gemini API key is not configured.", provider=self.provider_id)

        target_model = model or "gemini-2.5-flash"
        base = self.settings.gemini_base_url.rstrip("/")
        url = f"{base}/models/{target_model}:streamGenerateContent?alt=sse"
        headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}

        system_inst, contents = self._convert_messages(messages)
        gen_cfg: dict[str, Any] = {"temperature": temperature}
        if max_tokens:
            gen_cfg["maxOutputTokens"] = max_tokens
        if json_format and not tools:
            gen_cfg["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {"contents": contents, "generationConfig": gen_cfg}
        if system_inst:
            payload["systemInstruction"] = system_inst
        gemini_tools = self._convert_tools(tools)
        if gemini_tools:
            payload["tools"] = gemini_tools

        client = self._get_client()
        spec = find_model_spec(self.provider_id, target_model)

        async def _open_stream():
            req = client.build_request("POST", url, json=payload, headers=headers, timeout=self._timeout_getter())
            resp = await client.send(req, stream=True)
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                await resp.aclose()
                _raise_for_http_status(self.provider_id, resp.status_code, body, resp.headers)
            return resp

        try:
            response = await retry_with_backoff(_open_stream, cancel_event=cancel_event)
        except httpx.ConnectError as exc:
            raise LLMConnectionError(f"Cannot connect to Gemini API: {exc}", provider=self.provider_id, retryable=True) from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("Gemini API request timed out.", provider=self.provider_id, retryable=True) from exc

        collected_calls: list[dict[str, Any]] = []
        final_usage: TokenUsage | None = None

        try:
            async for line in response.aiter_lines():
                if cancel_event and cancel_event.is_set():
                    break
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if not data_str:
                    continue
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if chunk.get("usageMetadata"):
                    um = chunk["usageMetadata"]
                    in_tok = int(um.get("promptTokenCount") or 0)
                    out_tok = int(um.get("candidatesTokenCount") or 0)
                    reas_tok = int(um.get("thoughtsTokenCount") or 0)
                    cost = spec.estimate_cost(in_tok, out_tok) if spec else 0.0
                    final_usage = TokenUsage(
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        reasoning_tokens=reas_tok,
                        cost_usd=cost,
                    )

                for cand in chunk.get("candidates") or []:
                    content = cand.get("content") or {}
                    for part in content.get("parts") or []:
                        if "text" in part and part["text"]:
                            if part.get("thought"):
                                yield StreamDelta(thinking=part["text"])
                            else:
                                yield StreamDelta(text=part["text"])
                        if "functionCall" in part:
                            fc = part["functionCall"]
                            collected_calls.append(_normalize_tool_call(fc.get("name", ""), fc.get("args") or {}))
        finally:
            await response.aclose()

        if collected_calls or final_usage:
            yield StreamDelta(tool_calls=collected_calls, usage=final_usage)


class AnthropicProvider(_PooledHTTPMixin, BaseLLMProvider):
    """Native Anthropic Messages API provider with streaming, thinking, and tool use."""

    provider_id = "anthropic"
    display_name = "Anthropic Claude"

    def __init__(self, settings: Settings):
        super().__init__(lambda: settings.request_timeout_seconds)
        self.settings = settings

    def is_configured(self) -> bool:
        return bool(self.settings.anthropic_api_key.strip())

    async def check_health(self) -> tuple[bool, str | None, str | None]:
        if not self.is_configured():
            return False, None, "Anthropic API key not configured."
        return True, "Anthropic API ready", None

    async def list_models(self, active_model: str = "") -> list[ModelInfo]:
        specs = CLOUD_MODEL_CATALOG["anthropic"]
        models = [
            ModelInfo(
                name=spec.id,
                family="anthropic",
                parameter_size=f"{spec.context_window // 1000}k ctx",
                is_active=(spec.id == active_model),
            )
            for spec in specs
        ]
        if active_model and all(m.name != active_model for m in models):
            models.insert(0, ModelInfo(name=active_model, family="anthropic", is_active=True))
        return models

    @staticmethod
    def _convert_messages(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        system_chunks: list[str] = []
        out: list[dict[str, Any]] = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content") or ""
            if role == "system":
                if content:
                    system_chunks.append(str(content))
                continue

            if role == "assistant":
                blocks: list[dict[str, Any]] = []
                if content:
                    blocks.append({"type": "text", "text": str(content)})
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    args = _sanitize_args_for_history(fn.get("arguments") or {})
                    if not isinstance(args, dict):
                        args = {}
                    blocks.append({
                        "type": "tool_use",
                        "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:10]}",
                        "name": fn.get("name", ""),
                        "input": args,
                    })
                if blocks:
                    out.append({"role": "assistant", "content": blocks})
                continue

            if role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": msg.get("tool_call_id") or "toolu_0",
                    "content": str(content),
                }
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
                continue

            if out and out[-1]["role"] == "user":
                if isinstance(out[-1]["content"], list):
                    out[-1]["content"].append({"type": "text", "text": str(content)})
                else:
                    out[-1]["content"] = f"{out[-1]['content']}\n{content}"
            else:
                out.append({"role": "user", "content": str(content)})

        return "\n\n".join(system_chunks), out

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if not tools:
            return None
        converted = []
        for tool in tools:
            fn = tool.get("function") or {}
            converted.append({
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            })
        return converted

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_format: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamDelta]:
        api_key = self.settings.anthropic_api_key.strip()
        if not api_key:
            raise LLMAuthenticationError("Anthropic API key is not configured.", provider=self.provider_id)

        target_model = model or "claude-sonnet-4-20250514"
        url = f"{self.settings.anthropic_base_url.rstrip('/')}/messages"
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        system_text, anthropic_msgs = self._convert_messages(messages)
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": anthropic_msgs,
            "max_tokens": max_tokens or self.settings.num_predict_agent or 4096,
            "temperature": temperature,
            "stream": True,
        }
        if system_text:
            payload["system"] = system_text
        anthropic_tools = self._convert_tools(tools)
        if anthropic_tools:
            payload["tools"] = anthropic_tools

        client = self._get_client()
        spec = find_model_spec(self.provider_id, target_model)

        async def _open_stream():
            req = client.build_request("POST", url, json=payload, headers=headers, timeout=self._timeout_getter())
            resp = await client.send(req, stream=True)
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                await resp.aclose()
                _raise_for_http_status(self.provider_id, resp.status_code, body, resp.headers)
            return resp

        try:
            response = await retry_with_backoff(_open_stream, cancel_event=cancel_event)
        except httpx.ConnectError as exc:
            raise LLMConnectionError(f"Cannot connect to Anthropic API: {exc}", provider=self.provider_id, retryable=True) from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("Anthropic API request timed out.", provider=self.provider_id, retryable=True) from exc

        blocks: dict[int, dict[str, Any]] = {}
        completed_calls: list[dict[str, Any]] = []
        in_tok = 0
        out_tok = 0

        try:
            async for line in response.aiter_lines():
                if cancel_event and cancel_event.is_set():
                    break
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if not data_str:
                    continue
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                ev_type = ev.get("type")
                if ev_type == "message_start":
                    usage = (ev.get("message") or {}).get("usage") or {}
                    in_tok = int(usage.get("input_tokens") or 0)
                elif ev_type == "content_block_start":
                    idx = int(ev.get("index", 0))
                    cb = ev.get("content_block") or {}
                    blocks[idx] = {
                        "type": cb.get("type"),
                        "id": cb.get("id", ""),
                        "name": cb.get("name", ""),
                        "input_json": "",
                    }
                elif ev_type == "content_block_delta":
                    idx = int(ev.get("index", 0))
                    delta = ev.get("delta") or {}
                    d_type = delta.get("type")
                    if d_type == "text_delta" and delta.get("text"):
                        yield StreamDelta(text=delta["text"])
                    elif d_type == "thinking_delta" and delta.get("thinking"):
                        yield StreamDelta(thinking=delta["thinking"])
                    elif d_type == "input_json_delta" and idx in blocks:
                        blocks[idx]["input_json"] += delta.get("partial_json", "")
                elif ev_type == "content_block_stop":
                    idx = int(ev.get("index", 0))
                    blk = blocks.pop(idx, None)
                    if blk and blk["type"] == "tool_use" and blk["name"]:
                        completed_calls.append(
                            _normalize_tool_call(blk["name"], blk["input_json"], blk["id"] or None)
                        )
                elif ev_type == "message_delta":
                    usage = ev.get("usage") or {}
                    out_tok = int(usage.get("output_tokens") or out_tok)
        finally:
            await response.aclose()

        cost = spec.estimate_cost(in_tok, out_tok) if spec else 0.0
        usage = TokenUsage(input_tokens=in_tok, output_tokens=out_tok, cost_usd=cost)
        yield StreamDelta(tool_calls=completed_calls, usage=usage)


class OllamaProvider(BaseLLMProvider):
    """Local Ollama provider wrapping OllamaClient for backward compatibility."""

    provider_id = "ollama"
    display_name = "Ollama (Local)"

    def __init__(self, ollama_client: OllamaClient):
        self.client = ollama_client

    def is_configured(self) -> bool:
        return True

    async def check_health(self) -> tuple[bool, str | None, str | None]:
        return await self.client.check_health()

    async def list_models(self, active_model: str = "") -> list[ModelInfo]:
        try:
            return await self.client.list_models()
        except OllamaClientError:
            return []

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_format: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamDelta]:
        try:
            if tools:
                tool_calls: list[dict[str, Any]] = []
                kwargs: dict[str, Any] = {
                    "model": model,
                    "cancel_event": cancel_event,
                    "tool_calls_out": tool_calls,
                    "num_predict": max_tokens,
                }
                if temperature != 0.2:
                    kwargs["temperature"] = temperature
                async for token in self.client.chat_stream_with_tools(
                    messages,
                    tools,
                    **kwargs,
                ):
                    yield StreamDelta(text=token)
                if tool_calls:
                    normalized = [
                        _normalize_tool_call(
                            str((tc.get("function") or {}).get("name") or ""),
                            (tc.get("function") or {}).get("arguments") or {},
                            tc.get("id"),
                        )
                        for tc in tool_calls
                    ]
                    yield StreamDelta(tool_calls=normalized)
            elif json_format:
                text = await self.client.chat_complete(
                    messages=messages,
                    model=model,
                    temperature=temperature,
                    json_format=True,
                    cancel_event=cancel_event,
                    num_predict=max_tokens,
                )
                if text:
                    yield StreamDelta(text=text)
            else:
                async for token in self.client.chat_stream(
                    messages=messages,
                    model=model,
                    temperature=temperature,
                    cancel_event=cancel_event,
                ):
                    yield StreamDelta(text=token)
        except OllamaConnectionError as exc:
            raise LLMConnectionError(str(exc), provider=self.provider_id) from exc
        except OllamaTimeoutError as exc:
            raise LLMTimeoutError(str(exc), provider=self.provider_id) from exc
        except OllamaClientError as exc:
            raise LLMError(str(exc), provider=self.provider_id) from exc

    async def aclose(self) -> None:
        await self.client.aclose()
