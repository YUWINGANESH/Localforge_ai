"""Tests for the runtime settings inspection and update endpoints."""
import pytest
from httpx import ASGITransport, AsyncClient

from app.config.settings import Settings, get_settings
from app.main import app


@pytest.mark.asyncio
async def test_get_settings():
    """Verify GET /api/settings returns all key configuration fields."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/settings")
        assert response.status_code == 200
        data = response.json()
        assert "app_name" in data
        assert "active_model" in data
        assert "max_reasoning_turns" in data
        assert "max_repair_attempts" in data
        assert "context_window" in data


@pytest.mark.asyncio
async def test_patch_settings_valid():
    """Verify PATCH /api/settings hot-updates mutable fields."""
    test_settings = Settings()
    app.dependency_overrides[get_settings] = lambda: test_settings

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            payload = {
                "max_reasoning_turns": 24,
                "max_repair_attempts": 6,
                "context_window": 8192,
                "request_timeout_seconds": 90.0,
                "num_predict_chat": 640,
                "enable_thinking": True,
                "keep_alive": "45m",
            }
            response = await client.patch("/api/settings", json=payload)
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "updated"
            assert "max_reasoning_turns" in data["changed_fields"]
            assert data["current"]["max_reasoning_turns"] == 24
            assert data["current"]["max_repair_attempts"] == 6
            assert data["current"]["context_window"] == 8192
            assert data["current"]["request_timeout_seconds"] == 90.0
            assert data["current"]["num_predict_chat"] == 640
            assert data["current"]["enable_thinking"] is True
            assert data["current"]["keep_alive"] == "45m"

            # Verify in the settings instance
            assert test_settings.max_reasoning_turns == 24
            assert test_settings.max_repair_attempts == 6
            assert test_settings.context_window == 8192
            assert test_settings.num_predict_chat == 640
            assert test_settings.enable_thinking is True
            assert test_settings.keep_alive == "45m"
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_patch_settings_validation_bounds():
    """Verify PATCH /api/settings rejects out-of-range bounds."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # max_reasoning_turns must be ge=4, le=64
        response = await client.patch("/api/settings", json={"max_reasoning_turns": 1})
        assert response.status_code == 422

        # max_repair_attempts must be ge=1, le=10
        response = await client.patch("/api/settings", json={"max_repair_attempts": 99})
        assert response.status_code == 422

def test_ollama_options_and_thinking_flags():
    """Verify inference options carry the tuning knobs and think flag correctly."""
    s = Settings(context_window=2048, num_batch=256, num_predict_chat=512, num_thread=0, num_gpu=None)

    opts = s.ollama_options(temperature=0.1, num_predict=512)
    assert opts["num_ctx"] == 2048
    assert opts["num_batch"] == 256
    assert opts["num_predict"] == 512
    assert opts["temperature"] == 0.1
    assert opts["num_keep"] == s.num_keep
    assert "num_thread" not in opts, "0 means Ollama auto-detects CPU threads"
    assert "num_gpu" not in opts

    tuned = Settings(num_thread=8, num_gpu=99)
    tuned_opts = tuned.ollama_options()
    assert tuned_opts["num_thread"] == 8
    assert tuned_opts["num_gpu"] == 99
    assert "num_predict" not in tuned_opts

    # Reasoning models get an explicit think=false unless the user opts in.
    assert s.thinking_flag_for("qwen3:4b") is False
    assert s.thinking_flag_for("deepseek-r1:7b") is False
    assert s.thinking_flag_for("granite4.2:3b") is False
    assert s.thinking_flag_for("nemotron-3-nano:4b") is False
    assert s.thinking_flag_for("granite4:3b-h") is None
    assert s.thinking_flag_for("ministral-3:3b") is None
    assert s.thinking_flag_for("qwen2.5-coder:3b") is None
    assert Settings(enable_thinking=True).thinking_flag_for("granite4.2:3b") is True
    assert Settings(enable_thinking=True).thinking_flag_for("qwen3:4b") is True

def test_preferred_installed_model_selection():
    """Verify the backend prefers tool-capable models that fit the GPU."""
    s = Settings(_env_file=None)

    installed = [
        "qwen2.5-coder:7b",
        "qwen2.5-coder:3b",
        "qwen3.5:4b",
        "granite4:3b",
        "granite4:3b-h",
        "granite4.2:3b",
    ]
    assert s.preferred_installed_model(installed) == "granite4.2:3b"
    assert s.preferred_installed_model(["granite4:3b", "granite4:3b-h"]) == "granite4:3b-h"
    assert s.preferred_installed_model(["qwen3.5:4b", "granite4:3b"]) == "granite4:3b"
    assert s.preferred_installed_model(["qwen3.5:4b", "nemotron-3-nano:4b", "ministral-3:3b"]) == "nemotron-3-nano:4b"
    assert s.preferred_installed_model(["qwen3.5:4b", "qwen2.5-coder:3b"]) == "qwen3.5:4b"

    # Matching a bare family tag resolves to the concrete installed tag
    assert s.preferred_installed_model(["qwen2.5-coder:3b-instruct-q4_K_M"]) == "qwen2.5-coder:3b-instruct-q4_K_M"
    assert s.preferred_installed_model(["qwen3:4b"]) == "qwen3:4b"
    assert s.preferred_installed_model(["llama3.2:3b"]) is None
