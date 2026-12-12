"""Unit & integration tests for the multi-provider cloud LLM layer."""
from __future__ import annotations

from unittest.mock import patch

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from app.config.settings import Settings, get_settings
from app.llm.base import LLMRateLimitError
from app.llm.router import LLMRouter
from app.main import app


class _FakeStreamResponse:
    """Minimal async streaming response mock for httpx.AsyncClient.send(..., stream=True)."""

    def __init__(self, status_code: int, lines: list[str], headers: dict[str, str] | None = None, body_text: str = ""):
        self.status_code = status_code
        self._lines = lines
        self.headers = httpx.Headers(headers or {})
        self._body_text = body_text

    async def aiter_lines(self):
        for line in self._lines:
            yield line

    async def aread(self) -> bytes:
        return self._body_text.encode("utf-8")

    async def aclose(self) -> None:
        return None


def test_router_target_resolution():
    settings = Settings(active_provider="deepseek", active_model="deepseek-chat")
    router = LLMRouter(settings=settings)

    assert router.resolve_target() == ("deepseek", "deepseek-chat")
    assert router.resolve_target(model="deepseek-reasoner") == ("deepseek", "deepseek-reasoner")
    assert router.resolve_target(model="gemini:gemini-2.5-flash") == ("gemini", "gemini-2.5-flash")
    assert router.resolve_target(model="claude-sonnet-4-20250514") == ("anthropic", "claude-sonnet-4-20250514")
    assert router.resolve_target(model="gpt-4.1-mini") == ("openai", "gpt-4.1-mini")
    assert router.resolve_target(model="anthropic/claude-sonnet-4") == ("openrouter", "anthropic/claude-sonnet-4")
    assert router.resolve_target(model="ollama:qwen2.5-coder:3b") == ("ollama", "qwen2.5-coder:3b")


@pytest.mark.asyncio
async def test_deepseek_streaming_reasoning_tools_and_usage():
    settings = Settings(active_provider="deepseek", deepseek_api_key="sk-test-secret-1234")
    router = LLMRouter(settings=settings)

    sse_lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"Thinking about files..."}}]}',
        'data: {"choices":[{"delta":{"content":"Let me check."}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"list_files","arguments":"{\\"dir"}}]}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ectory\\":\\".\\"}"}}]},"finish_reason":"tool_calls"}]}',
        'data: {"choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":200,"completion_tokens_details":{"reasoning_tokens":50}}}',
        "data: [DONE]",
    ]
    fake_resp = _FakeStreamResponse(200, sse_lines)

    async def fake_send(_req, stream=False):
        return fake_resp

    with patch.object(httpx.AsyncClient, "send", side_effect=fake_send):
        deltas = [
            d
            async for d in router.stream_events(
                [{"role": "user", "content": "list files"}],
                model="deepseek-reasoner",
                usage_scope="test-ds",
            )
        ]

    thinking = "".join(d.thinking for d in deltas)
    text = "".join(d.text for d in deltas)
    calls = [c for d in deltas for c in d.tool_calls]
    assert thinking == "Thinking about files..."
    assert text == "Let me check."
    assert len(calls) == 1
    assert calls[0]["id"] == "call_1"
    assert calls[0]["function"]["name"] == "list_files"
    assert calls[0]["function"]["arguments"] == {"directory": "."}

    usage = router.usage_tracker.get_scope("test-ds")
    assert usage["input_tokens"] == 1000
    assert usage["output_tokens"] == 200
    assert usage["reasoning_tokens"] == 50
    assert usage["cost_usd"] > 0
    await router.aclose()


@pytest.mark.asyncio
async def test_gemini_streaming_thought_and_function_call():
    settings = Settings(active_provider="gemini", gemini_api_key="AIza-test-key")
    router = LLMRouter(settings=settings)

    sse_lines = [
        'data: {"candidates":[{"content":{"parts":[{"thought":true,"text":"Planning step"}]}}]}',
        'data: {"candidates":[{"content":{"parts":[{"text":"Reading file"},{"functionCall":{"name":"read_file","args":{"path":"app.py"}}}]}}],"usageMetadata":{"promptTokenCount":500,"candidatesTokenCount":100,"thoughtsTokenCount":25}}',
    ]
    fake_resp = _FakeStreamResponse(200, sse_lines)

    async def fake_send(_req, stream=False):
        return fake_resp

    with patch.object(httpx.AsyncClient, "send", side_effect=fake_send):
        deltas = [
            d
            async for d in router.stream_events(
                [{"role": "system", "content": "Be concise"}, {"role": "user", "content": "read app.py"}],
                model="gemini:gemini-2.5-flash",
                usage_scope="test-gem",
            )
        ]

    assert "".join(d.thinking for d in deltas) == "Planning step"
    assert "".join(d.text for d in deltas) == "Reading file"
    calls = [c for d in deltas for c in d.tool_calls]
    assert calls[0]["function"]["name"] == "read_file"
    assert calls[0]["function"]["arguments"] == {"path": "app.py"}
    assert router.usage_tracker.get_scope("test-gem")["total_tokens"] == 600
    await router.aclose()


@pytest.mark.asyncio
async def test_anthropic_streaming_thinking_and_tool_use():
    settings = Settings(active_provider="anthropic", anthropic_api_key="sk-ant-test")
    router = LLMRouter(settings=settings)

    sse_lines = [
        'data: {"type":"message_start","message":{"usage":{"input_tokens":400}}}',
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking"}}',
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Checking tests..."}}',
        'data: {"type":"content_block_stop","index":0}',
        'data: {"type":"content_block_start","index":1,"content_block":{"type":"text"}}',
        'data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Running pytest."}}',
        'data: {"type":"content_block_stop","index":1}',
        'data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_9","name":"run_tests"}}',
        'data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\\"test_path\\": \\"tests\\"}"}}',
        'data: {"type":"content_block_stop","index":2}',
        'data: {"type":"message_delta","usage":{"output_tokens":80}}',
    ]
    fake_resp = _FakeStreamResponse(200, sse_lines)

    async def fake_send(_req, stream=False):
        return fake_resp

    with patch.object(httpx.AsyncClient, "send", side_effect=fake_send):
        deltas = [
            d
            async for d in router.stream_events(
                [{"role": "user", "content": "run tests"}],
                model="anthropic:claude-sonnet-4-20250514",
                usage_scope="test-ant",
            )
        ]

    assert "".join(d.thinking for d in deltas) == "Checking tests..."
    assert "".join(d.text for d in deltas) == "Running pytest."
    calls = [c for d in deltas for c in d.tool_calls]
    assert len(calls) == 1
    assert calls[0]["id"] == "toolu_9"
    assert calls[0]["function"]["name"] == "run_tests"
    assert calls[0]["function"]["arguments"] == {"test_path": "tests"}
    assert router.usage_tracker.get_scope("test-ant")["total_tokens"] == 480
    await router.aclose()


@pytest.mark.asyncio
async def test_rate_limit_retry_succeeds():
    settings = Settings(active_provider="deepseek", deepseek_api_key="sk-test")
    router = LLMRouter(settings=settings)
    attempts = {"count": 0}

    async def fake_send(_req, stream=False):
        attempts["count"] += 1
        if attempts["count"] == 1:
            return _FakeStreamResponse(429, [], headers={"Retry-After": "0.01"}, body_text="rate limited")
        return _FakeStreamResponse(
            200,
            ['data: {"choices":[{"delta":{"content":"Recovered!"}}]}', "data: [DONE]"],
        )

    with patch.object(httpx.AsyncClient, "send", side_effect=fake_send):
        text = "".join([t async for t in router.chat_stream([{"role": "user", "content": "hi"}])])

    assert attempts["count"] == 2
    assert text == "Recovered!"
    await router.aclose()


@pytest.mark.asyncio
async def test_rate_limit_exhausted_raises():
    settings = Settings(active_provider="deepseek", deepseek_api_key="sk-test")
    router = LLMRouter(settings=settings)

    async def fake_send(_req, stream=False):
        return _FakeStreamResponse(429, [], headers={"Retry-After": "0.01"}, body_text="too many requests")

    with patch.object(httpx.AsyncClient, "send", side_effect=fake_send):
        with pytest.raises(LLMRateLimitError):
            _ = [t async for t in router.chat_stream([{"role": "user", "content": "hi"}])]
    await router.aclose()


@pytest.mark.asyncio
async def test_settings_masks_api_keys_and_catalog_lists_cloud_models():
    test_settings = Settings(deepseek_api_key="sk-super-secret-value-9999")
    app.dependency_overrides[get_settings] = lambda: test_settings

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            res = await client.get("/api/settings")
            assert res.status_code == 200
            raw = res.text
            assert "sk-super-secret-value-9999" not in raw
            data = res.json()
            assert data["deepseek_api_key_set"] is True
            assert data["deepseek_api_key_masked"] == "sk-s...9999"

            patch_res = await client.patch(
                "/api/settings",
                json={
                    "gemini_api_key": "AIza-new-key-1234",
                    "coordinator_model": "deepseek-reasoner",
                    "swarm_max_concurrent_workers": 6,
                },
            )
            assert patch_res.status_code == 200
            assert "sk-super-secret-value-9999" not in patch_res.text
            assert "AIza-new-key-1234" not in patch_res.text
            assert test_settings.gemini_api_key == "AIza-new-key-1234"
            assert test_settings.coordinator_model == "deepseek-reasoner"
            assert test_settings.swarm_max_concurrent_workers == 6

            cat_res = await client.get("/api/models/catalog")
            assert cat_res.status_code == 200
            cat = cat_res.json()
            names = {m["name"] for m in cat["models"]}
            assert {"deepseek-chat", "deepseek-reasoner", "gemini-2.5-flash", "claude-sonnet-4-20250514"} <= names
            assert cat["providers"]["deepseek"]["configured"] is True
            assert cat["providers"]["gemini"]["configured"] is True

            act_res = await client.post("/api/models/active", json={"model_name": "gemini:gemini-2.5-flash"})
            assert act_res.status_code == 200
            assert test_settings.active_provider == "gemini"
            assert test_settings.active_model == "gemini-2.5-flash"
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_deepseek_prefix_cache_discount_tracking():
    settings = Settings(active_provider="deepseek", deepseek_api_key="sk-test-cache-1234")
    router = LLMRouter(settings=settings)

    sse_lines = [
        'data: {"choices":[{"delta":{"content":"Cached reply."}}]}',
        (
            'data: {"choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":100,'
            '"prompt_cache_hit_tokens":800,"prompt_cache_miss_tokens":200}}'
        ),
        "data: [DONE]",
    ]
    fake_resp = _FakeStreamResponse(200, sse_lines)

    async def fake_send(_req, stream=False):
        return fake_resp

    with patch.object(httpx.AsyncClient, "send", side_effect=fake_send):
        _ = [
            d
            async for d in router.stream_events(
                [{"role": "user", "content": "hi"}],
                model="deepseek-chat",
                usage_scope="cache-ds",
            )
        ]

    usage = router.usage_tracker.get_scope("cache-ds")
    assert usage["input_tokens"] == 1000
    assert usage["cache_hit_tokens"] == 800
    assert usage["cache_hit_rate"] == pytest.approx(0.8)
    # 200 miss * $0.27/1M + 800 hit * $0.027/1M + 100 out * $1.10/1M
    expected_cost = round((200 / 1_000_000) * 0.27 + (800 / 1_000_000) * 0.027 + (100 / 1_000_000) * 1.10, 6)
    assert usage["cost_usd"] == pytest.approx(expected_cost, rel=1e-4)
    await router.aclose()


@pytest.mark.asyncio
async def test_truncated_tool_call_reports_finish_reason_and_sanitizes_history():
    from app.llm.providers import OpenAICompatibleProvider

    settings = Settings(active_provider="deepseek", deepseek_api_key="sk-test-trunc-1234")
    router = LLMRouter(settings=settings)

    sse_lines = [
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_trunc","function":{"name":"create_file","arguments":"{\\"path\\":\\"src/App.tsx\\",\\"content\\":\\"unterminated"}}]},"finish_reason":"length"}]}',
        "data: [DONE]",
    ]
    fake_resp = _FakeStreamResponse(200, sse_lines)

    async def fake_send(_req, stream=False):
        return fake_resp

    with patch.object(httpx.AsyncClient, "send", side_effect=fake_send):
        deltas = [
            d
            async for d in router.stream_events(
                [{"role": "user", "content": "create App.tsx"}],
                model="deepseek-chat",
                usage_scope="trunc-ds",
            )
        ]

    final = deltas[-1]
    assert final.finish_reason == "length"
    assert len(final.tool_calls) == 1
    err = final.tool_calls[0]["function"]["arguments"]["_json_parse_error"]
    assert "src/App.tsx" in err
    assert "append_file" in err

    # History formatter must strip _json_parse_error if ever present in assistant tool_calls
    formatted = OpenAICompatibleProvider._format_messages(
        [{"role": "assistant", "content": "", "tool_calls": final.tool_calls}],
        "deepseek-chat",
    )
    assert "_json_parse_error" not in formatted[0]["tool_calls"][0]["function"]["arguments"]
    assert formatted[0]["tool_calls"][0]["function"]["arguments"] == "{}"
    await router.aclose()

