"""Endpoints for inspecting and selecting cloud and local AI models."""
import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.config.settings import Settings, get_settings
from app.llm.hardware import assess_fit, detect_ram_gb, detect_vram_gb
from app.llm.ollama_client import (
    OllamaClient,
    OllamaClientError,
    OllamaConnectionError,
    get_ollama_client,
)
from app.llm.providers import CLOUD_MODEL_CATALOG
from app.llm.router import KNOWN_PROVIDERS, LLMRouter, get_llm_router
from app.schemas.models import (
    ModelInfo,
    ModelListResponse,
    ModelRecommendation,
    ModelRecommendationsResponse,
    SetActiveModelRequest,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/models", tags=["Models"])

CODE_MODEL_HINTS = ("coder", "code", "granite", "starcoder", "deepseek-coder")


def _rank_recommendations(
    recommendations: list[ModelRecommendation],
    preference_rank,
) -> list[ModelRecommendation]:
    """Rank by GPU fit, then the validated preference order, then size."""

    def sort_key(rec: ModelRecommendation) -> tuple[int, int, int, int, int]:
        fit_rank = {"gpu": 0, "hybrid": 1, "cpu": 2}.get(rec.placement, 3)
        pref_rank = preference_rank(rec.name)
        not_tool_capable = 0 if rec.supports_tools else 1
        size = rec.size_bytes if rec.size_bytes is not None else 1 << 62
        is_code = 1 if any(hint in rec.name.lower() for hint in CODE_MODEL_HINTS) else 0
        return (fit_rank, pref_rank, not_tool_capable, size, -is_code)

    ranked = sorted(recommendations, key=sort_key)
    if ranked:
        ranked[0].recommended = True
    return ranked


@router.get("/recommendations", response_model=ModelRecommendationsResponse)
async def model_recommendations(
    settings: Settings = Depends(get_settings),
    ollama_client: OllamaClient = Depends(get_ollama_client),
) -> ModelRecommendationsResponse:
    """Rank installed local Ollama models by how well they fit the detected GPU/CPU memory budget."""
    vram_gb = detect_vram_gb()
    ram_gb = detect_ram_gb()

    try:
        models = await ollama_client.list_models()
    except (OllamaConnectionError, OllamaClientError) as exc:
        return ModelRecommendationsResponse(
            connected=False,
            vram_gb=vram_gb,
            ram_gb=ram_gb,
            active_model=settings.active_model,
            recommendations=[],
            error=str(exc),
        )

    capabilities_by_model: dict[str, list[str]] = {}
    try:
        results = await asyncio.gather(
            *(ollama_client.get_model_capabilities(model.name) for model in models),
            return_exceptions=True,
        )
        for model, caps in zip(models, results):
            capabilities_by_model[model.name] = list(caps) if isinstance(caps, list) else []
    except Exception as exc:
        logger.debug("Could not query model capabilities: %s", exc)

    recommendations = []
    for model in models:
        fit = assess_fit(model.size_bytes, vram_gb, ram_gb)
        capabilities = capabilities_by_model.get(model.name, [])
        recommendations.append(
            ModelRecommendation(
                name=model.name,
                size_bytes=model.size_bytes,
                placement=fit.placement,
                expected_speed=fit.expected_speed,
                reason=fit.reason,
                capabilities=capabilities,
                supports_tools="tools" in capabilities,
            )
        )

    return ModelRecommendationsResponse(
        connected=True,
        vram_gb=vram_gb,
        ram_gb=ram_gb,
        active_model=settings.active_model,
        recommendations=_rank_recommendations(recommendations, settings.preference_rank),
    )


@router.get("/catalog")
async def list_model_catalog(
    probe_ollama: bool = False,
    settings: Settings = Depends(get_settings),
    ollama_client: OllamaClient = Depends(get_ollama_client),
):
    """Return all cloud + local models grouped with provider readiness statuses."""
    llm_router = LLMRouter(settings=settings, ollama_client=ollama_client)
    provider_statuses = await llm_router.get_provider_statuses()
    catalog: list[ModelInfo] = []

    for pid, specs in CLOUD_MODEL_CATALOG.items():
        configured = bool(provider_statuses.get(pid, {}).get("configured"))
        for spec in specs:
            catalog.append(
                ModelInfo(
                    name=spec.id,
                    provider=pid,
                    display_name=spec.display_name,
                    format="cloud",
                    family=pid,
                    parameter_size=f"{spec.context_window // 1000}k ctx",
                    supports_tools=spec.supports_tools,
                    supports_thinking=spec.supports_thinking,
                    configured=configured,
                    is_active=(settings.active_provider == pid and settings.active_model == spec.id),
                )
            )

    if probe_ollama or settings.active_provider == "ollama" or not isinstance(ollama_client, OllamaClient):
        try:
            ollama_models = await ollama_client.list_models()
            for m in ollama_models:
                m.provider = "ollama"
                m.configured = True
                m.is_active = settings.active_provider == "ollama" and m.name == settings.active_model
                catalog.append(m)
        except OllamaClientError:
            pass
    else:
        # Include default local Ollama entry without hammering the local daemon during cloud sessions.
        catalog.append(
            ModelInfo(
                name=settings.fallback_model or "granite4.2:3b",
                provider="ollama",
                display_name=f"{settings.fallback_model or 'granite4.2:3b'} (Local)",
                format="gguf",
                family="ollama",
                configured=True,
                is_active=False,
            )
        )

    return {
        "active_provider": settings.active_provider,
        "active_model": settings.active_model,
        "coordinator_model": settings.coordinator_model or settings.active_model,
        "worker_model": settings.worker_model or settings.active_model,
        "verifier_model": settings.verifier_model or settings.active_model,
        "providers": provider_statuses,
        "models": [m.model_dump(mode="json") for m in catalog],
    }


@router.get("", response_model=ModelListResponse)
async def list_models(
    settings: Settings = Depends(get_settings),
    ollama_client: OllamaClient = Depends(get_ollama_client),
) -> ModelListResponse:
    """List models for the active provider (and cloud catalog when using cloud providers)."""
    llm_router = LLMRouter(settings=settings, ollama_client=ollama_client)
    provider_statuses = await llm_router.get_provider_statuses()

    if settings.active_provider == "ollama" or not isinstance(ollama_client, OllamaClient):
        try:
            models = await ollama_client.list_models()
            for m in models:
                m.provider = "ollama"
            return ModelListResponse(
                connected=True,
                active_provider="ollama",
                active_model=settings.active_model,
                models=models,
                providers=provider_statuses,
                total_count=len(models),
                error=None,
            )
        except OllamaConnectionError as exc:
            return ModelListResponse(
                connected=False,
                active_provider="ollama",
                active_model=settings.active_model,
                models=[],
                providers=provider_statuses,
                total_count=0,
                error=str(exc),
            )
        except OllamaClientError as exc:
            return ModelListResponse(
                connected=False,
                active_provider="ollama",
                active_model=settings.active_model,
                models=[],
                providers=provider_statuses,
                total_count=0,
                error=f"Ollama error: {exc}",
            )

    # Cloud-first mode: return catalogued cloud models + any local Ollama models
    models_out: list[ModelInfo] = []
    for pid, specs in CLOUD_MODEL_CATALOG.items():
        configured = bool(provider_statuses.get(pid, {}).get("configured"))
        for spec in specs:
            models_out.append(
                ModelInfo(
                    name=spec.id,
                    provider=pid,
                    display_name=spec.display_name,
                    format="cloud",
                    family=pid,
                    parameter_size=f"{spec.context_window // 1000}k ctx",
                    supports_tools=spec.supports_tools,
                    supports_thinking=spec.supports_thinking,
                    configured=configured,
                    is_active=(settings.active_provider == pid and settings.active_model == spec.id),
                )
            )
    try:
        for om in await ollama_client.list_models():
            om.provider = "ollama"
            om.is_active = False
            models_out.append(om)
    except OllamaClientError:
        pass

    active_status = provider_statuses.get(settings.active_provider, {})
    connected = bool(active_status.get("connected"))
    return ModelListResponse(
        connected=connected,
        active_provider=settings.active_provider,
        active_model=settings.active_model,
        models=models_out,
        providers=provider_statuses,
        total_count=len(models_out),
        error=active_status.get("error"),
    )


@router.post("/active")
async def set_active_model(
    payload: SetActiveModelRequest,
    settings: Settings = Depends(get_settings),
    ollama_client: OllamaClient = Depends(get_ollama_client),
):
    """Switch the active provider and model for subsequent tasks."""
    raw_name = payload.model_name.strip()
    if not raw_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Model name cannot be empty.",
        )

    llm_router = LLMRouter(settings=settings, ollama_client=ollama_client)
    # Also ensure global router shares any runtime settings change
    _ = get_llm_router()

    provider_id, model_name = llm_router.resolve_target(model=raw_name, provider=payload.provider)
    if provider_id not in KNOWN_PROVIDERS:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unknown provider '{provider_id}'.")

    settings.active_provider = provider_id
    settings.active_model = model_name
    settings.default_model = model_name

    if provider_id == "ollama":
        is_installed = await ollama_client.is_model_installed(model_name)
        return {
            "status": "success",
            "active_provider": provider_id,
            "active_model": settings.active_model,
            "is_installed": is_installed,
            "warning": None
            if is_installed
            else f"Model '{model_name}' was not detected in local Ollama repository. Run 'ollama pull {model_name}' to download it.",
        }

    prov = llm_router.get_provider(provider_id)
    configured = prov.is_configured()
    return {
        "status": "success",
        "active_provider": provider_id,
        "active_model": settings.active_model,
        "is_installed": configured,
        "warning": None
        if configured
        else f"{prov.display_name} API key is not configured yet. Add it in Settings or .env.",
    }
