"""Health and diagnostics endpoints."""
import sys
from datetime import UTC, datetime

from fastapi import APIRouter, Depends

from app.config.settings import Settings, get_settings
from app.config.telemetry import get_memory_stats
from app.llm.ollama_client import OllamaClient, get_ollama_client
from app.llm.router import LLMRouter, get_llm_router
from app.schemas.health import HealthResponse, OllamaStatus

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
async def get_health(
    probe_ollama: bool = False,
    settings: Settings = Depends(get_settings),
    ollama_client: OllamaClient = Depends(get_ollama_client),
) -> HealthResponse:
    """Check backend health, active cloud/local provider readiness, and telemetry."""
    llm_router = LLMRouter(settings=settings, ollama_client=ollama_client)
    global_router = get_llm_router()

    should_probe_ollama = (
        probe_ollama
        or settings.active_provider == "ollama"
        or not isinstance(ollama_client, OllamaClient)
    )
    if should_probe_ollama:
        ollama_ok, version, error = await ollama_client.check_health()
        active_model_installed = (
            await ollama_client.is_model_installed(settings.active_model) if ollama_ok else False
        )
    else:
        ollama_ok, version, error, active_model_installed = False, None, None, False

    provider_statuses = await llm_router.get_provider_statuses()
    provider_statuses["ollama"]["connected"] = ollama_ok
    provider_statuses["ollama"]["info"] = f"Ollama {version}" if ollama_ok else None
    provider_statuses["ollama"]["error"] = error

    active_prov = settings.active_provider
    if active_prov == "ollama" or not isinstance(ollama_client, OllamaClient):
        overall_ok = ollama_ok
    else:
        overall_ok = bool(provider_statuses.get(active_prov, {}).get("configured"))

    status_str = "healthy" if overall_ok else "degraded"

    return HealthResponse(
        status=status_str,
        app_name=settings.app_name,
        version=settings.app_version,
        timestamp=datetime.now(UTC),
        python_version=sys.version.split()[0],
        workspace_root=str(settings.get_effective_workspace()),
        active_provider=settings.active_provider,
        active_model=settings.active_model,
        providers=provider_statuses,
        usage=global_router.usage_tracker.get_total(),
        ollama=OllamaStatus(
            connected=ollama_ok,
            base_url=settings.ollama_base_url,
            version=version,
            active_model=settings.active_model,
            active_model_installed=active_model_installed,
            error=error,
        ),
        memory=get_memory_stats(),
    )


@router.get("/")
async def root(settings: Settings = Depends(get_settings)):
    """Root status summary."""
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "active_provider": settings.active_provider,
        "active_model": settings.active_model,
        "status": "online",
        "docs_url": "/docs",
    }
