"""Tests for model catalog and selection endpoints."""
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from app.llm.ollama_client import OllamaConnectionError, get_ollama_client
from app.main import app
from app.schemas.models import ModelInfo


@pytest.mark.asyncio
async def test_list_models_success():
    """Verify listing models when Ollama is available."""
    mock_ollama = AsyncMock()
    sample_model = ModelInfo(
        name="qwen2.5-coder:7b",
        size_bytes=4700000000,
        modified_at=datetime.now(UTC),
        format="gguf",
        family="qwen2",
        parameter_size="7.6B",
        quantization_level="Q4_K_M",
        is_active=True,
    )
    mock_ollama.list_models.return_value = [sample_model]

    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/models")
            assert response.status_code == 200
            data = response.json()
            assert data["connected"] is True
            assert data["total_count"] == 1
            assert len(data["models"]) == 1
            assert data["models"][0]["name"] == "qwen2.5-coder:7b"
            assert data["models"][0]["is_active"] is True
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_list_models_ollama_offline():
    """Verify listing models gracefully handles offline Ollama."""
    mock_ollama = AsyncMock()
    mock_ollama.list_models.side_effect = OllamaConnectionError("Connection refused")

    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/models")
            assert response.status_code == 200
            data = response.json()
            assert data["connected"] is False
            assert data["total_count"] == 0
            assert "Connection refused" in data["error"]
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_set_active_model():
    """Verify switching the active model."""
    mock_ollama = AsyncMock()
    mock_ollama.is_model_installed.return_value = True

    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/api/models/active", json={"model_name": "qwen3:4b"})
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "success"
            assert data["active_model"] == "qwen3:4b"
            assert data["is_installed"] is True
            assert data["warning"] is None
    finally:
        app.dependency_overrides.clear()

@pytest.mark.asyncio
async def test_model_recommendations_rank_gpu_fit_first(monkeypatch):
    """Verify recommendations classify VRAM fit and put the fastest fit first."""
    mock_ollama = AsyncMock()
    mock_ollama.list_models.return_value = [
        ModelInfo(name="qwen2.5-coder:7b", size_bytes=int(4.7 * 1024**3), is_active=True),
        ModelInfo(name="qwen2.5-coder:3b", size_bytes=int(1.9 * 1024**3)),
        ModelInfo(name="qwen3.5:9b", size_bytes=int(6.6 * 1024**3)),
    ]

    async def fake_capabilities(name: str):
        return ["completion", "tools"] if "coder" in name else ["completion"]

    mock_ollama.get_model_capabilities = fake_capabilities
    monkeypatch.setattr("app.api.models.detect_vram_gb", lambda: 4.0)
    monkeypatch.setattr("app.api.models.detect_ram_gb", lambda: 16.0)
    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/models/recommendations")
            assert response.status_code == 200
            data = response.json()

            assert data["vram_gb"] == 4.0
            by_name = {rec["name"]: rec for rec in data["recommendations"]}
            assert by_name["qwen2.5-coder:3b"]["placement"] == "gpu"
            assert by_name["qwen2.5-coder:7b"]["placement"] == "hybrid"
            assert "CPU" in by_name["qwen2.5-coder:7b"]["reason"]

            assert data["recommendations"][0]["name"] == "qwen2.5-coder:3b"
            assert data["recommendations"][0]["recommended"] is True
            assert data["recommendations"][0]["supports_tools"] is True
            assert by_name["qwen3.5:9b"]["supports_tools"] is False
            assert sum(1 for rec in data["recommendations"] if rec["recommended"]) == 1
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_model_recommendations_offline():
    """Verify recommendations degrade gracefully when Ollama is unreachable."""
    mock_ollama = AsyncMock()
    mock_ollama.list_models.side_effect = OllamaConnectionError("Connection refused")
    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/models/recommendations")
            assert response.status_code == 200
            data = response.json()
            assert data["connected"] is False
            assert data["recommendations"] == []
            assert "Connection refused" in data["error"]
    finally:
        app.dependency_overrides.clear()
