"""LLM provider layer supporting DeepSeek, Gemini, OpenAI, Anthropic, OpenRouter, and Ollama."""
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
    UsageTracker,
    mask_secret,
)
from app.llm.ollama_client import (
    OllamaClient,
    OllamaClientError,
    OllamaConnectionError,
    OllamaTimeoutError,
    get_ollama_client,
)
from app.llm.providers import CLOUD_MODEL_CATALOG
from app.llm.router import DEFAULT_MODEL_BY_PROVIDER, KNOWN_PROVIDERS, LLMRouter, get_llm_router

__all__ = [
    "BaseLLMProvider",
    "CLOUD_MODEL_CATALOG",
    "DEFAULT_MODEL_BY_PROVIDER",
    "KNOWN_PROVIDERS",
    "LLMAuthenticationError",
    "LLMConnectionError",
    "LLMError",
    "LLMRateLimitError",
    "LLMRouter",
    "LLMTimeoutError",
    "ModelSpec",
    "OllamaClient",
    "OllamaClientError",
    "OllamaConnectionError",
    "OllamaTimeoutError",
    "StreamDelta",
    "TokenUsage",
    "UsageTracker",
    "get_llm_router",
    "get_ollama_client",
    "mask_secret",
]
