"""API routers package for LocalForge-AI 3.0."""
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

__all__ = [
    "agent_router",
    "assistant_router",
    "health_router",
    "memory_router",
    "models_router",
    "chat_router",
    "context_router",
    "approvals_router",
    "settings_router",
    "swarm_router",
]
