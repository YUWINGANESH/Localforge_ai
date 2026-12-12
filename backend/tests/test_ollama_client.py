"""Unit tests for the Ollama async client."""
from unittest.mock import MagicMock, patch

import httpx
import pytest

from app.config.settings import Settings
from app.llm.ollama_client import OllamaClient


@pytest.mark.asyncio
async def test_ollama_check_health_success():
    """Test successful health check."""
    settings = Settings(ollama_base_url="http://mock-ollama:11434")
    client = OllamaClient(settings=settings)

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"version": "0.4.16"}

    with patch.object(httpx.AsyncClient, "get", return_value=mock_resp):
        ok, version, error = await client.check_health()
        assert ok is True
        assert version == "0.4.16"
        assert error is None


@pytest.mark.asyncio
async def test_ollama_check_health_connection_error():
    """Test health check when daemon is offline."""
    settings = Settings(ollama_base_url="http://invalid-host:11434")
    client = OllamaClient(settings=settings)

    with patch.object(httpx.AsyncClient, "get", side_effect=httpx.ConnectError("Failed to connect")):
        ok, version, error = await client.check_health()
        assert ok is False
        assert version is None
        assert "Cannot connect" in error

def test_build_chat_payload_applies_performance_options():
    """Verify keep_alive, think and num_predict reach the Ollama payload."""
    settings = Settings(context_window=4096, num_predict_chat=777, num_predict_agent=2000,
                        keep_alive="15m", enable_thinking=False)
    client = OllamaClient(settings=settings)

    payload = client.build_chat_payload(
        [{"role": "user", "content": "hi"}], model="qwen3:4b", temperature=0.15, num_predict=777
    )
    assert payload["keep_alive"] == "15m"
    assert payload["think"] is False
    assert payload["options"]["num_ctx"] == 4096
    assert payload["options"]["num_predict"] == 777
    assert payload["options"]["temperature"] == 0.15
    assert "format" not in payload

    agent_payload = client.build_chat_payload(
        [{"role": "user", "content": "hi"}],
        model="qwen2.5-coder:3b",
        num_predict=settings.num_predict_agent,
        json_format=True,
    )
    assert agent_payload["format"] == "json"
    assert "think" not in agent_payload, "non-thinking families must not receive a think field"
    assert agent_payload["options"]["num_predict"] == 2000

@pytest.mark.asyncio
async def test_pooled_client_supports_repeated_calls():
    """The shared httpx client must be reusable across sequential requests."""
    client = OllamaClient(settings=Settings(ollama_base_url="http://mock-ollama:11434"))

    version_resp = MagicMock(status_code=200)
    version_resp.json.return_value = {"version": "0.40.21"}
    tags_resp = MagicMock(status_code=200)
    tags_resp.json.return_value = {"models": [{"name": "qwen2.5-coder:3b", "size": 1900000000}]}

    def fake_get(url, **_kwargs):
        return tags_resp if url.endswith("/api/tags") else version_resp

    with patch.object(httpx.AsyncClient, "get", side_effect=fake_get):
        for _ in range(3):
            ok, version, error = await client.check_health()
            assert ok is True
            assert version == "0.40.21"
            assert error is None

        models = await client.list_models()
        assert [m.name for m in models] == ["qwen2.5-coder:3b"]

    await client.aclose()
