"""Application settings and configuration management for LocalForge-AI 3.0."""
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# Model families that emit hidden reasoning tokens. Sending think=false on these
# removes the long "thinking" prelude on local Ollama inference.
THINKING_MODEL_PREFIXES = (
    "qwen3",
    "deepseek-r1",
    "qwq",
    "magistral",
    "phi4-reasoning",
    "nemotron-3-nano",
    "granite4.2",
    "gemma4",
    "lfm2.5",
)


def is_thinking_model(model_name: str) -> bool:
    """Return True when the model family supports the Ollama `think` toggle."""
    return model_name.strip().lower().startswith(THINKING_MODEL_PREFIXES)


class Settings(BaseSettings):
    """LocalForge-AI 3.0 Backend Configuration Settings."""

    # Application details
    app_name: str = "LocalForge-AI"
    app_version: str = "3.0.0"
    debug: bool = False

    # Server network settings
    host: str = "127.0.0.1"
    port: int = 8765

    # Active LLM Provider & Model Selection (Cloud-first, DeepSeek primary)
    active_provider: str = "deepseek"
    default_model: str = "deepseek-chat"
    fallback_model: str = "granite4:3b-h"
    active_model: str = "deepseek-chat"

    # Per-role Swarm Model Overrides (empty = inherit active_model)
    coordinator_model: str = ""
    worker_model: str = ""
    verifier_model: str = ""

    # Cloud API Keys & Base URLs (loaded from env / .env; never logged or returned unmasked)
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com/v1"

    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    anthropic_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com/v1"

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # Ollama Local Inference Settings (optional selectable local provider)
    ollama_base_url: str = "http://127.0.0.1:11434"
    context_window: int = 4096
    request_timeout_seconds: float = 300.0

    # Inference performance tuning (passed straight to Ollama)
    num_predict_chat: int = 2048
    num_predict_agent: int = 8192
    num_batch: int = 512
    num_thread: int = 0
    num_gpu: int | None = None
    num_keep: int = 24
    keep_alive: str = "30m"
    enable_thinking: bool = False

    # Context assembly budgets (tokens) and scan caching
    chat_context_tokens: int = 800
    agent_context_tokens: int = 1800
    workspace_scan_cache_seconds: float = 20.0

    # Preferred local Ollama models
    model_preference_order: str = (
        "granite4.2:3b,"
        "granite4:3b-h,"
        "granite4:3b,"
        "nemotron-3-nano:4b,"
        "ministral-3:3b,"
        "qwen3.5:4b,"
        "qwen3:4b,"
        "phi4-mini,"
        "qwen2.5-coder:7b-instruct-q3_K_M,"
        "qwen2.5-coder:3b,"
        "qwen2.5-coder:7b"
    )

    # Agent & Orchestrator Limits
    approval_mode: Literal["manual", "auto", "turbo"] = "auto"
    max_reasoning_turns: int = 16
    max_repair_attempts: int = 4
    max_concurrent_tasks: int = 1
    max_observation_chars: int = 3600

    # Swarm Multi-Agent Settings
    swarm_max_concurrent_workers: int = 4
    swarm_max_steps_per_worker: int = 36
    swarm_max_coordinator_steps: int = 80
    swarm_default_workspace_mode: str = "branch"
    swarm_read_file_lines: int = 400
    swarm_coord_landing_reserve_steps: int = 10

    # Active Workspace Sandbox
    workspace_root: str | None = None

    # Persistence
    database_path: str = "localforge.db"

    # Logging
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=False,
    )

    def get_effective_workspace(self) -> Path:
        """Return the resolved workspace directory, defaulting to current working directory."""
        if self.workspace_root:
            return Path(self.workspace_root).resolve()
        return Path.cwd().resolve()

    def ollama_options(
        self,
        *,
        temperature: float = 0.2,
        num_predict: int | None = None,
    ) -> dict[str, Any]:
        """Build the Ollama `options` block once so every request is tuned identically."""
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_ctx": self.context_window,
            "num_batch": self.num_batch,
            "repeat_penalty": 1.1,
            "repeat_last_n": 64,
            "top_p": 0.9,
            "top_k": 40,
        }
        if num_predict:
            options["num_predict"] = num_predict
        if self.num_keep > 0:
            options["num_keep"] = self.num_keep
        if self.num_thread > 0:
            options["num_thread"] = self.num_thread
        if self.num_gpu is not None:
            options["num_gpu"] = self.num_gpu
        return options

    def thinking_flag_for(self, model_name: str) -> bool | None:
        """Return the `think` payload value, or None to let Ollama use its default."""
        if not is_thinking_model(model_name):
            return None
        return self.enable_thinking

    def preference_rank(self, model_name: str) -> int:
        """Return this model's position in the preference list (lower is better)."""
        entries = [entry.strip() for entry in self.model_preference_order.split(",") if entry.strip()]
        lower = model_name.lower()
        for index, candidate in enumerate(entries):
            candidate_lower = candidate.lower()
            if ":" in candidate_lower:
                if lower == candidate_lower or lower.startswith(f"{candidate_lower}-"):
                    return index
            elif lower.split(":")[0] == candidate_lower:
                return index
        return len(entries)

    def preferred_installed_model(self, installed: list[str]) -> str | None:
        """Return the highest-priority installed model, or None when none match."""
        limit = len([e for e in self.model_preference_order.split(",") if e.strip()])
        ranked = [(self.preference_rank(name), name) for name in installed]
        ranked = [(rank, name) for rank, name in ranked if rank < limit]
        return min(ranked, key=lambda item: item[0])[1] if ranked else None


@lru_cache
def get_settings() -> Settings:
    """Return cached instance of application settings."""
    return Settings()
