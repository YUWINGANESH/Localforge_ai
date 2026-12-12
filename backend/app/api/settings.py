"""Runtime settings inspection and hot-update endpoint (never leaks raw API keys)."""
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.config.settings import Settings, get_settings
from app.llm.base import mask_secret
from app.llm.router import DEFAULT_MODEL_BY_PROVIDER, KNOWN_PROVIDERS

router = APIRouter(prefix="/api/settings", tags=["Settings"])

SECRET_KEY_FIELDS = (
    "deepseek_api_key",
    "gemini_api_key",
    "openai_api_key",
    "anthropic_api_key",
    "openrouter_api_key",
)


class SettingsPatchRequest(BaseModel):
    """Fields that the VS Code extension may update at runtime without a restart."""
    active_provider: str | None = Field(None, description="Active LLM provider id")
    default_model: str | None = Field(None, description="Active model name")
    active_model: str | None = Field(None, description="Alias for default_model")
    coordinator_model: str | None = Field(None, description="Swarm coordinator model override")
    worker_model: str | None = Field(None, description="Swarm worker model override")
    verifier_model: str | None = Field(None, description="Swarm verifier model override")

    # Cloud API keys & base URLs (never returned unmasked)
    deepseek_api_key: str | None = None
    deepseek_base_url: str | None = None
    gemini_api_key: str | None = None
    gemini_base_url: str | None = None
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    anthropic_api_key: str | None = None
    anthropic_base_url: str | None = None
    openrouter_api_key: str | None = None
    openrouter_base_url: str | None = None
    ollama_base_url: str | None = None

    # Swarm & approval controls
    approval_mode: Literal["manual", "auto", "turbo"] | None = None
    swarm_max_concurrent_workers: int | None = Field(None, ge=1, le=12)
    swarm_max_steps_per_worker: int | None = Field(None, ge=4, le=80)
    swarm_max_coordinator_steps: int | None = Field(None, ge=12, le=150)
    swarm_default_workspace_mode: str | None = None

    context_window: int | None = Field(None, ge=512, le=32768)
    max_reasoning_turns: int | None = Field(None, ge=4, le=64)
    max_repair_attempts: int | None = Field(None, ge=1, le=10)
    request_timeout_seconds: float | None = Field(None, ge=10, le=600)
    max_concurrent_tasks: int | None = Field(None, ge=1, le=12)

    # Inference performance tuning
    num_predict_chat: int | None = Field(None, ge=64, le=8192)
    num_predict_agent: int | None = Field(None, ge=64, le=16384)
    num_batch: int | None = Field(None, ge=32, le=2048)
    num_thread: int | None = Field(None, ge=0, le=64)
    num_gpu: int | None = Field(None, ge=-1, le=999)
    keep_alive: str | None = Field(None, max_length=32)
    enable_thinking: bool | None = None

    # Context assembly
    max_observation_chars: int | None = Field(None, ge=400, le=16000)
    chat_context_tokens: int | None = Field(None, ge=200, le=8000)
    agent_context_tokens: int | None = Field(None, ge=200, le=8000)


def _secret_status(settings: Settings) -> dict[str, object]:
    status: dict[str, object] = {}
    for field in SECRET_KEY_FIELDS:
        val = getattr(settings, field, "") or ""
        status[f"{field}_set"] = bool(val.strip())
        status[f"{field}_masked"] = mask_secret(val)
    return status


def _current_settings_snapshot(settings: Settings) -> dict:
    snap = {
        "active_provider": settings.active_provider,
        "active_model": settings.active_model,
        "coordinator_model": settings.coordinator_model,
        "worker_model": settings.worker_model,
        "verifier_model": settings.verifier_model,
        "approval_mode": settings.approval_mode,
        "swarm_max_concurrent_workers": settings.swarm_max_concurrent_workers,
        "swarm_max_steps_per_worker": settings.swarm_max_steps_per_worker,
        "swarm_max_coordinator_steps": settings.swarm_max_coordinator_steps,
        "swarm_default_workspace_mode": settings.swarm_default_workspace_mode,
        "context_window": settings.context_window,
        "max_reasoning_turns": settings.max_reasoning_turns,
        "max_repair_attempts": settings.max_repair_attempts,
        "request_timeout_seconds": settings.request_timeout_seconds,
        "max_concurrent_tasks": settings.max_concurrent_tasks,
        "num_predict_chat": settings.num_predict_chat,
        "num_predict_agent": settings.num_predict_agent,
        "num_batch": settings.num_batch,
        "num_thread": settings.num_thread,
        "num_gpu": settings.num_gpu,
        "keep_alive": settings.keep_alive,
        "enable_thinking": settings.enable_thinking,
        "max_observation_chars": settings.max_observation_chars,
        "chat_context_tokens": settings.chat_context_tokens,
        "agent_context_tokens": settings.agent_context_tokens,
    }
    snap.update(_secret_status(settings))
    return snap


@router.get("")
async def get_current_settings(settings: Settings = Depends(get_settings)):
    """Return the current effective backend settings (with API keys safely masked)."""
    res = {
        "app_name": settings.app_name,
        "app_version": settings.app_version,
        "active_provider": settings.active_provider,
        "default_model": settings.default_model,
        "active_model": settings.active_model,
        "fallback_model": settings.fallback_model,
        "coordinator_model": settings.coordinator_model,
        "worker_model": settings.worker_model,
        "verifier_model": settings.verifier_model,
        "deepseek_base_url": settings.deepseek_base_url,
        "gemini_base_url": settings.gemini_base_url,
        "openai_base_url": settings.openai_base_url,
        "anthropic_base_url": settings.anthropic_base_url,
        "openrouter_base_url": settings.openrouter_base_url,
        "ollama_base_url": settings.ollama_base_url,
        "approval_mode": settings.approval_mode,
        "swarm_max_concurrent_workers": settings.swarm_max_concurrent_workers,
        "swarm_max_steps_per_worker": settings.swarm_max_steps_per_worker,
        "swarm_max_coordinator_steps": settings.swarm_max_coordinator_steps,
        "swarm_default_workspace_mode": settings.swarm_default_workspace_mode,
        "context_window": settings.context_window,
        "max_reasoning_turns": settings.max_reasoning_turns,
        "max_repair_attempts": settings.max_repair_attempts,
        "max_concurrent_tasks": settings.max_concurrent_tasks,
        "request_timeout_seconds": settings.request_timeout_seconds,
        "workspace_root": settings.workspace_root,
        "database_path": settings.database_path,
        "log_level": settings.log_level,
        "num_predict_chat": settings.num_predict_chat,
        "num_predict_agent": settings.num_predict_agent,
        "num_batch": settings.num_batch,
        "num_thread": settings.num_thread,
        "num_gpu": settings.num_gpu,
        "num_keep": settings.num_keep,
        "keep_alive": settings.keep_alive,
        "enable_thinking": settings.enable_thinking,
        "max_observation_chars": settings.max_observation_chars,
        "chat_context_tokens": settings.chat_context_tokens,
        "agent_context_tokens": settings.agent_context_tokens,
        "workspace_scan_cache_seconds": settings.workspace_scan_cache_seconds,
        "model_preference_order": settings.model_preference_order,
    }
    res.update(_secret_status(settings))
    return res


@router.patch("")
async def patch_settings(
    payload: SettingsPatchRequest,
    settings: Settings = Depends(get_settings),
):
    """Hot-update mutable runtime settings without restarting the backend."""
    changed: list[str] = []

    if payload.active_provider is not None:
        prov = payload.active_provider.strip().lower()
        if prov in KNOWN_PROVIDERS:
            settings.active_provider = prov
            changed.append("active_provider")
            if payload.active_model is None and payload.default_model is None:
                default_m = DEFAULT_MODEL_BY_PROVIDER.get(prov)
                if default_m:
                    settings.active_model = default_m
                    settings.default_model = default_m
                    changed.append("active_model")

    model_name = payload.active_model or payload.default_model
    if model_name is not None:
        settings.default_model = model_name
        settings.active_model = model_name
        changed.append("active_model")

    for field in (
        "coordinator_model",
        "worker_model",
        "verifier_model",
        "deepseek_base_url",
        "gemini_base_url",
        "openai_base_url",
        "anthropic_base_url",
        "openrouter_base_url",
        "ollama_base_url",
        "swarm_max_concurrent_workers",
        "swarm_max_steps_per_worker",
        "swarm_default_workspace_mode",
        "context_window",
        "max_reasoning_turns",
        "max_repair_attempts",
        "request_timeout_seconds",
        "max_concurrent_tasks",
        "num_predict_chat",
        "num_predict_agent",
        "num_batch",
        "num_thread",
        "num_gpu",
        "keep_alive",
        "enable_thinking",
        "max_observation_chars",
        "chat_context_tokens",
        "agent_context_tokens",
    ):
        value = getattr(payload, field)
        if value is not None:
            setattr(settings, field, value)
            changed.append(field)

    # Apply API keys only when a non-empty value is supplied (ignore blank placeholder updates)
    for secret_field in SECRET_KEY_FIELDS:
        secret_val = getattr(payload, secret_field)
        if secret_val is not None and secret_val.strip():
            setattr(settings, secret_field, secret_val.strip())
            changed.append(f"{secret_field}_set")

    return {
        "status": "updated",
        "changed_fields": changed,
        "current": _current_settings_snapshot(settings),
    }
