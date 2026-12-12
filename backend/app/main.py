"""Entry point and application factory for LocalForge-AI 2.0 FastAPI backend."""
import asyncio
import logging
from contextlib import asynccontextmanager, suppress
from logging.handlers import RotatingFileHandler
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.agent import router as agent_router
from app.api.approvals import router as approvals_router
from app.api.assistant import router as assistant_router
from app.api.chat import router as chat_router
from app.api.context import router as context_router
from app.api.health import router as health_router
from app.api.memory import router as memory_router
from app.api.models import router as models_router
from app.api.settings import router as settings_router
from app.api.swarm import router as swarm_router
from app.config.settings import get_settings
from app.llm.hardware import assess_fit, detect_ram_gb, detect_vram_gb
from app.llm.ollama_client import OllamaClient, get_ollama_client
from app.llm.router import get_llm_router
from app.swarm.workspace_manager import cleanup_stale_swarms

# Configure structured logging (console + rotating local log file)
settings = get_settings()
log_handlers: list[logging.Handler] = [logging.StreamHandler()]
try:
    log_dir = Path(".localforge")
    log_dir.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        log_dir / "localforge.log",
        maxBytes=2_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    log_handlers.append(file_handler)
except OSError:
    pass

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=log_handlers,
)
logger = logging.getLogger("localforge")


async def _warm_up_model(ollama_client: OllamaClient) -> None:
    """
    Preload the active model so the first request does not pay model-load time,
    and surface a clear warning when the configured model cannot fit in VRAM.
    """
    try:
        models = await ollama_client.list_models()
    except Exception as exc:  # Ollama offline is not a backend failure
        logger.debug("Skipping model warm-up: %s", exc)
        return

    if not models:
        return

    installed_names = [m.name.lower() for m in models]

    def is_installed(name: str) -> bool:
        base = name.split(":")[0].lower()
        return any(n == name.lower() or n.split(":")[0] == base for n in installed_names)

    active = settings.active_model
    if not is_installed(active):
        preferred = settings.preferred_installed_model([m.name for m in models])
        if preferred:
            logger.warning(
                "Active model '%s' is not installed locally; switching to the best installed option '%s'.",
                active,
                preferred,
            )
            settings.active_model = preferred
            settings.default_model = preferred
            active = preferred
        else:
            logger.warning(
                "Active model '%s' is not installed. Run 'ollama pull %s' before using the agent.",
                active,
                active,
            )

    size_bytes = next((m.size_bytes for m in models if m.name.lower() == active.lower()), None)
    fit = assess_fit(size_bytes, detect_vram_gb(), detect_ram_gb())
    if fit.placement in ("hybrid", "cpu"):
        logger.warning(
            "Model '%s' will run %s, which is slow: %s "
            "See GET /api/models/recommendations for faster options.",
            active,
            fit.placement,
            fit.reason,
        )
    elif fit.placement == "gpu":
        logger.info("Model '%s' fits fully in VRAM (%s).", active, fit.reason)

    capabilities = await ollama_client.get_model_capabilities(active)
    if capabilities is not None and "tools" not in capabilities:
        logger.warning(
            "Model '%s' does not support tool calling (%s). The assistant will answer but cannot "
            "read or change files with it. Recommended: 'granite4:3b'.",
            active,
            ", ".join(capabilities) or "no capabilities",
        )

    ok = await ollama_client.preload_model(active)
    logger.info("Model preload for '%s' %s.", active, "finished" if ok else "skipped/failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle events management for startup and shutdown."""
    logger.info("Starting LocalForge-AI 3.0 backend on %s:%s", settings.host, settings.port)
    logger.info(
        "Active provider: %s | Active model: %s | Swarm max workers: %s",
        settings.active_provider,
        settings.active_model,
        settings.swarm_max_concurrent_workers,
    )
    ws_root = settings.get_effective_workspace()
    logger.info("Workspace directory: %s", ws_root)
    cleaned = cleanup_stale_swarms(ws_root)
    if cleaned:
        logger.info("Cleaned up %d stale swarm workspace(s).", cleaned)

    ollama_client = get_ollama_client()
    llm_router = get_llm_router()
    warm_up_task = (
        asyncio.create_task(_warm_up_model(ollama_client))
        if settings.active_provider == "ollama"
        else None
    )

    yield

    if warm_up_task is not None:
        warm_up_task.cancel()
        with suppress(asyncio.CancelledError):
            await warm_up_task
    await llm_router.aclose()
    await ollama_client.aclose()
    logger.info("LocalForge-AI backend shutting down gracefully.")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Autonomous Multi-Agent Coding Assistant & /swarm orchestrator powered by Cloud LLMs and optional local Ollama.",
    lifespan=lifespan,
)

# Enable CORS for VS Code Webviews and local browser tools
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API Routers
app.include_router(health_router)
app.include_router(models_router)
app.include_router(chat_router)
app.include_router(assistant_router)
app.include_router(context_router)
app.include_router(approvals_router)
app.include_router(agent_router)
app.include_router(memory_router)
app.include_router(settings_router)
app.include_router(swarm_router)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Safe global exception handler preventing raw stack leakage."""
    logger.exception("Unhandled server exception on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={
            "error": "InternalServerError",
            "message": "An unexpected error occurred inside LocalForge-AI backend.",
            "path": request.url.path,
        },
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=settings.debug)
