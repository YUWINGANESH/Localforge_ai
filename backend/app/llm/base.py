"""Unified multi-provider LLM abstractions, usage tracking, and retry utilities."""
from __future__ import annotations

import asyncio
import logging
import random
import threading
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

from app.schemas.models import ModelInfo

logger = logging.getLogger(__name__)

T = TypeVar("T")


class LLMError(Exception):
    """Base exception for all LLM provider errors."""

    def __init__(self, message: str, *, provider: str = "", status_code: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable


class LLMConnectionError(LLMError):
    """Raised when an LLM endpoint cannot be reached."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM request times out."""


class LLMRateLimitError(LLMError):
    """Raised when a provider returns HTTP 429 or rate-limit exhaustion."""

    def __init__(self, message: str, *, provider: str = "", retry_after: float | None = None):
        super().__init__(message, provider=provider, status_code=429, retryable=True)
        self.retry_after = retry_after


class LLMAuthenticationError(LLMError):
    """Raised when an API key is missing, invalid, or unauthorized."""


@dataclass
class TokenUsage:
    """Token counts and estimated USD cost for a single generation or aggregate."""

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cache_hit_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, other: TokenUsage | None) -> None:
        if not other:
            return
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.reasoning_tokens += other.reasoning_tokens
        self.cache_hit_tokens += other.cache_hit_tokens
        self.cost_usd += other.cost_usd

    def to_dict(self) -> dict[str, Any]:
        hit_rate = round(self.cache_hit_tokens / self.input_tokens, 3) if self.input_tokens > 0 else 0.0
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
            "cache_hit_rate": hit_rate,
            "total_tokens": self.input_tokens + self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
        }


@dataclass
class ModelSpec:
    """Static metadata and pricing for a catalogued model."""

    id: str
    provider: str
    display_name: str
    context_window: int = 128000
    supports_tools: bool = True
    supports_thinking: bool = False
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0
    cache_hit_cost_per_1m: float = 0.0

    def estimate_cost(self, input_tokens: int, output_tokens: int, cache_hit_tokens: int = 0) -> float:
        cached = max(0, min(input_tokens, cache_hit_tokens))
        uncached = max(0, input_tokens - cached)
        hit_rate = self.cache_hit_cost_per_1m if self.cache_hit_cost_per_1m > 0 else self.input_cost_per_1m
        return (
            uncached * self.input_cost_per_1m
            + cached * hit_rate
            + output_tokens * self.output_cost_per_1m
        ) / 1_000_000.0


@dataclass
class StreamDelta:
    """Normalized incremental chunk from any LLM provider."""

    text: str = ""
    thinking: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: TokenUsage | None = None
    finish_reason: str | None = None


class UsageTracker:
    """Thread-safe cumulative token and cost tracker across sessions and swarm members."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total = TokenUsage()
        self._by_scope: dict[str, TokenUsage] = {}

    def record(self, scope: str, usage: TokenUsage | None) -> None:
        if not usage:
            return
        with self._lock:
            self._total.add(usage)
            bucket = self._by_scope.setdefault(scope, TokenUsage())
            bucket.add(usage)

    def get_scope(self, scope: str) -> dict[str, Any]:
        with self._lock:
            return self._by_scope.get(scope, TokenUsage()).to_dict()

    def get_total(self) -> dict[str, Any]:
        with self._lock:
            return self._total.to_dict()


class BaseLLMProvider(ABC):
    """Abstract async provider interface implemented by all cloud and local backends."""

    provider_id: str
    display_name: str

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when the provider has the credentials/config needed to run."""

    @abstractmethod
    async def check_health(self) -> tuple[bool, str | None, str | None]:
        """Return (connected, version_or_info, error_message)."""

    @abstractmethod
    async def list_models(self, active_model: str = "") -> list[ModelInfo]:
        """Return available models for this provider."""

    @abstractmethod
    def stream_chat(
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
        """Stream normalized text, thinking, tool calls, and usage deltas."""

    async def aclose(self) -> None:
        """Close any pooled HTTP clients."""
        return None


def mask_secret(value: str | None) -> str:
    """Mask an API key for safe display in API responses and UI."""
    if not value:
        return ""
    stripped = value.strip()
    if len(stripped) <= 8:
        return "*" * len(stripped)
    return f"{stripped[:4]}...{stripped[-4:]}"


async def retry_with_backoff(
    operation: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 20.0,
    cancel_event: asyncio.Event | None = None,
) -> T:
    """Run an async operation with exponential backoff for retryable LLM errors."""
    attempt = 0
    while True:
        try:
            return await operation()
        except LLMRateLimitError as exc:
            attempt += 1
            if attempt > max_retries:
                raise
            delay = exc.retry_after if exc.retry_after is not None else min(max_delay, base_delay * (2 ** (attempt - 1)))
            delay += random.uniform(0.05, 0.35)
            logger.warning("Rate limited by %s (attempt %d/%d); retrying in %.2fs", exc.provider, attempt, max_retries, delay)
        except LLMError as exc:
            if not exc.retryable:
                raise
            attempt += 1
            if attempt > max_retries:
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1))) + random.uniform(0.05, 0.35)
            logger.warning("Transient error from %s (attempt %d/%d): %s; retrying in %.2fs", exc.provider, attempt, max_retries, exc, delay)

        if cancel_event and cancel_event.is_set():
            raise asyncio.CancelledError("Cancelled during retry backoff")
        await asyncio.sleep(delay)
