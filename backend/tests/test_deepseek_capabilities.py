"""Comprehensive unit and integration tests for DeepSeek 1M-context capabilities."""
from __future__ import annotations

import json
import os
from unittest.mock import patch

import httpx
import pytest

from app.config.settings import Settings
from app.llm.base import (
    LLMAuthenticationError,
    LLMError,
    LLMRateLimitError,
    ModelSpec,
)
from app.llm.providers import (
    CLOUD_MODEL_CATALOG,
    OpenAICompatibleProvider,
    _normalize_tool_call,
    find_model_spec,
    get_model_context_window,
)
from app.llm.router import LLMRouter
from app.orchestrator.tool_helpers import (
    append_tool_turn_to_history,
    build_context_warning,
    check_context_warning,
)

_ENV_SETTINGS = Settings()
HAS_DEEPSEEK = bool(_ENV_SETTINGS.deepseek_api_key.strip())
RUN_LIVE_TESTS = os.environ.get("LOCALFORGE_LIVE_TESTS") == "1"


class _FakeStreamResponse:
    """Minimal async streaming response mock for httpx.AsyncClient.send(..., stream=True)."""

    def __init__(
        self,
        status_code: int,
        lines: list[str],
        headers: dict[str, str] | None = None,
        body_text: str = "",
    ):
        self.status_code = status_code
        self._lines = lines
        self.headers = httpx.Headers(headers or {})
        self._body_text = body_text
        self.closed = False

    async def aiter_lines(self):
        for line in self._lines:
            yield line

    async def aread(self) -> bytes:
        return self._body_text.encode("utf-8")

    async def aclose(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# 1. Model catalog & target resolution
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_deepseek_catalog_specs_1m_context_and_pricing():
    """Verify CLOUD_MODEL_CATALOG['deepseek'] 1M context, pricing, and capability flags."""
    specs = CLOUD_MODEL_CATALOG["deepseek"]
    by_id = {spec.id: spec for spec in specs}
    assert set(by_id) == {"deepseek-chat", "deepseek-reasoner"}

    chat = by_id["deepseek-chat"]
    assert chat.provider == "deepseek"
    assert chat.context_window == 1_000_000
    assert chat.supports_tools is True
    assert chat.supports_thinking is False
    assert chat.input_cost_per_1m == pytest.approx(0.27)
    assert chat.output_cost_per_1m == pytest.approx(1.10)
    assert chat.cache_hit_cost_per_1m == pytest.approx(0.027)

    reasoner = by_id["deepseek-reasoner"]
    assert reasoner.provider == "deepseek"
    assert reasoner.context_window == 1_000_000
    assert reasoner.supports_tools is True
    assert reasoner.supports_thinking is True
    assert reasoner.input_cost_per_1m == pytest.approx(0.55)
    assert reasoner.output_cost_per_1m == pytest.approx(2.19)
    assert reasoner.cache_hit_cost_per_1m == pytest.approx(0.055)

    assert find_model_spec("deepseek", "deepseek-chat") == chat
    assert find_model_spec("deepseek", "deepseek-reasoner") == reasoner
    assert find_model_spec("deepseek", "deepseek-nonexistent") is None

    router = LLMRouter(settings=Settings(active_provider="deepseek", deepseek_api_key="sk-test-1234"))
    try:
        listed = await router.get_provider("deepseek").list_models(active_model="deepseek-reasoner")
        listed_by_name = {m.name: m for m in listed}
        assert listed_by_name["deepseek-chat"].parameter_size == "1000k ctx"
        assert listed_by_name["deepseek-chat"].is_active is False
        assert listed_by_name["deepseek-reasoner"].parameter_size == "1000k ctx"
        assert listed_by_name["deepseek-reasoner"].is_active is True
    finally:
        await router.aclose()


def test_deepseek_router_resolve_target_and_context_window():
    """Verify target resolution and 1M context window lookup for known and unknown deepseek-* names."""
    router = LLMRouter(settings=Settings(active_provider="deepseek", active_model="deepseek-chat"))

    assert router.resolve_target() == ("deepseek", "deepseek-chat")
    assert router.resolve_target(model="deepseek-chat") == ("deepseek", "deepseek-chat")
    assert router.resolve_target(model="deepseek-reasoner") == ("deepseek", "deepseek-reasoner")
    assert router.resolve_target(model="deepseek:deepseek-chat") == ("deepseek", "deepseek-chat")
    assert router.resolve_target(model="deepseek:deepseek-reasoner") == ("deepseek", "deepseek-reasoner")
    assert router.resolve_target(model="deepseek:deepseek-v4") == ("deepseek", "deepseek-v4")
    assert router.resolve_target(model="deepseek-v4-preview") == ("deepseek", "deepseek-v4-preview")
    assert router.resolve_target(model="deepseek-coder-next") == ("deepseek", "deepseek-coder-next")
    assert router.resolve_target(provider="deepseek") == ("deepseek", "deepseek-chat")

    # Even with a small fallback like 4096, DeepSeek models must resolve to 1,000,000.
    assert get_model_context_window("deepseek", "deepseek-chat", fallback=4096) == 1_000_000
    assert get_model_context_window("deepseek", "deepseek-reasoner", fallback=4096) == 1_000_000
    assert get_model_context_window("deepseek", "deepseek-v4-preview", fallback=4096) == 1_000_000
    assert get_model_context_window("", "deepseek-unknown-next", fallback=4096) == 1_000_000
    assert get_model_context_window("deepseek", "", fallback=4096) == 1_000_000
    assert get_model_context_window("deepseek", "custom-alias", fallback=4096) == 1_000_000


# ---------------------------------------------------------------------------
# 2. Context warning thresholds at 1M
# ---------------------------------------------------------------------------


def test_context_warning_thresholds_at_1m():
    """Verify 75% warning (750k), 90% critical (900k), and safe 100k levels on 1M context."""
    ctx_window = get_model_context_window("deepseek", "deepseek-chat", fallback=4096)
    assert ctx_window == 1_000_000

    assert build_context_warning(100_000, ctx_window, model="deepseek-chat") is None
    assert build_context_warning(749_999, ctx_window, model="deepseek-chat") is None

    warn = build_context_warning(750_000, ctx_window, model="deepseek-chat", source="assistant")
    assert warn is not None
    assert warn["level"] == "warning"
    assert warn["input_tokens"] == 750_000
    assert warn["context_window"] == 1_000_000
    assert warn["usage_pct"] == 75.0
    assert warn["model"] == "deepseek-chat"
    assert warn["source"] == "assistant"
    assert "new conversation" in warn["message"].lower()

    crit = build_context_warning(900_000, ctx_window, model="deepseek-reasoner", source="swarm")
    assert crit is not None
    assert crit["level"] == "critical"
    assert crit["input_tokens"] == 900_000
    assert crit["context_window"] == 1_000_000
    assert crit["usage_pct"] == 90.0
    assert crit["model"] == "deepseek-reasoner"
    assert crit["source"] == "swarm"
    assert "new conversation" in crit["message"].lower()

    # Escalation & deduplication across steps
    first = check_context_warning(750_000, ctx_window, last_level=None, model="deepseek-chat")
    assert first is not None and first["level"] == "warning"
    assert check_context_warning(850_000, ctx_window, last_level="warning", model="deepseek-chat") is None
    second = check_context_warning(900_000, ctx_window, last_level="warning", model="deepseek-chat")
    assert second is not None and second["level"] == "critical"
    assert check_context_warning(980_000, ctx_window, last_level="critical", model="deepseek-chat") is None


# ---------------------------------------------------------------------------
# 3. DeepSeek Reasoner multi-turn tool calling
# ---------------------------------------------------------------------------


def test_format_messages_preserves_reasoning_content_only_for_reasoner():
    """Preserve reasoning_content on assistant tool_calls turns for deepseek-reasoner only."""
    raw_messages = [
        {"role": "user", "content": "Inspect config.py"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Need to read config.py before answering.",
            "tool_calls": [
                {
                    "id": "call_r1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": {"path": "config.py"}},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_r1",
            "name": "read_file",
            "content": "PORT = 8765",
        },
    ]

    reasoner_fmt = OpenAICompatibleProvider._format_messages(raw_messages, "deepseek-reasoner")
    assert reasoner_fmt[1]["reasoning_content"] == "Need to read config.py before answering."
    assert reasoner_fmt[1]["content"] is None
    assert reasoner_fmt[1]["tool_calls"][0]["function"]["arguments"] == '{"path": "config.py"}'
    assert reasoner_fmt[2] == {"role": "tool", "content": "PORT = 8765", "tool_call_id": "call_r1", "name": "read_file"}

    # Empty string reasoning_content is still preserved when explicitly present on reasoner turns
    empty_reas = OpenAICompatibleProvider._format_messages(
        [
            {
                "role": "assistant",
                "content": "Calling tool",
                "reasoning_content": "",
                "tool_calls": [{"id": "c0", "function": {"name": "list_files", "arguments": {}}}],
            }
        ],
        "deepseek-reasoner",
    )
    assert empty_reas[0]["reasoning_content"] == ""
    assert empty_reas[0]["content"] == "Calling tool"

    # Standard deepseek-chat omits reasoning_content cleanly
    chat_fmt = OpenAICompatibleProvider._format_messages(raw_messages, "deepseek-chat")
    assert "reasoning_content" not in chat_fmt[1]
    assert chat_fmt[1]["content"] is None


@pytest.mark.asyncio
async def test_deepseek_reasoner_multiturn_tool_calling_and_temperature():
    """Verify reasoning_content streaming, reasoning_tokens, temperature, and turn-2 history."""
    settings = Settings(
        active_provider="deepseek",
        deepseek_api_key="sk-test-reasoner-1234",
        openai_api_key="sk-test-openai-1234",
    )
    router = LLMRouter(settings=settings)
    captured_payloads: list[dict] = []

    turn1_lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"Step 1: check config. "}}]}',
        'data: {"choices":[{"delta":{"reasoning_content":"Step 2: call read_file."}}]}',
        (
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_r_1",'
            '"function":{"name":"read_file","arguments":"{\\"path\\":\\"app.py\\"}"}}]}}]}'
        ),
        'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}',
        (
            'data: {"choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":320,'
            '"completion_tokens_details":{"reasoning_tokens":180}}}'
        ),
        "data: [DONE]",
    ]
    turn2_lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"Verified file content."}}]}',
        'data: {"choices":[{"delta":{"content":"app.py defines main()."}}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
        (
            'data: {"choices":[],"usage":{"prompt_tokens":1500,"completion_tokens":90,'
            '"prompt_cache_hit_tokens":1100,'
            '"completion_tokens_details":{"reasoning_tokens":40}}}'
        ),
        "data: [DONE]",
    ]
    responses = iter([
        _FakeStreamResponse(200, turn1_lines),
        _FakeStreamResponse(200, turn2_lines),
        _FakeStreamResponse(200, ['data: {"choices":[{"delta":{"content":"ok"}}]}', "data: [DONE]"]),
    ])

    async def fake_send(req: httpx.Request, stream: bool = False):
        captured_payloads.append(json.loads(req.content.decode("utf-8")))
        return next(responses)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a workspace file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }
    ]
    messages: list[dict] = [{"role": "user", "content": "Inspect app.py"}]

    with patch.object(httpx.AsyncClient, "send", side_effect=fake_send):
        # Turn 1: stream reasoning + tool call
        t1_deltas = [
            d
            async for d in router.stream_events(
                messages,
                tools=tools,
                model="deepseek-reasoner",
                temperature=0.35,
                usage_scope="r1-multi",
            )
        ]

        t1_thinking = [d.thinking for d in t1_deltas if d.thinking]
        t1_text = "".join(d.text for d in t1_deltas)
        t1_calls = [c for d in t1_deltas for c in d.tool_calls]
        assert "".join(t1_thinking) == "Step 1: check config. Step 2: call read_file."
        assert t1_calls[0]["id"] == "call_r_1"
        assert t1_calls[0]["function"]["arguments"] == {"path": "app.py"}
        assert t1_deltas[-1].usage is not None
        assert t1_deltas[-1].usage.reasoning_tokens == 180

        # Append Turn 1 assistant + tool result to history
        append_tool_turn_to_history(
            messages,
            text=t1_text,
            thinking_parts=t1_thinking,
            valid_calls=t1_calls,
            tool_observations=[("call_r_1", "read_file", "def main():\n    return 42\n")],
            deferred_errors=[],
        )

        # Turn 2: model receives assistant turn with reasoning_content preserved + tool result
        t2_deltas = [
            d
            async for d in router.stream_events(
                messages,
                tools=tools,
                model="deepseek-reasoner",
                temperature=0.35,
                usage_scope="r1-multi",
            )
        ]
        assert "".join(d.text for d in t2_deltas) == "app.py defines main()."
        assert "".join(d.thinking for d in t2_deltas) == "Verified file content."

        # Also verify OpenAI o4-mini omits temperature while DeepSeek passes it safely
        _ = [
            d
            async for d in router.stream_events(
                [{"role": "user", "content": "hi"}],
                model="openai:o4-mini",
                temperature=0.35,
            )
        ]

    # Validate outgoing HTTP payloads
    assert captured_payloads[0]["model"] == "deepseek-reasoner"
    assert captured_payloads[0]["temperature"] == pytest.approx(0.35)
    assert captured_payloads[0]["stream_options"] == {"include_usage": True}

    t2_sent_messages = captured_payloads[1]["messages"]
    assert t2_sent_messages[1]["role"] == "assistant"
    assert t2_sent_messages[1]["reasoning_content"] == "Step 1: check config. Step 2: call read_file."
    assert t2_sent_messages[1]["content"] is None
    assert t2_sent_messages[1]["tool_calls"][0]["id"] == "call_r_1"
    assert t2_sent_messages[2]["role"] == "tool"
    assert t2_sent_messages[2]["tool_call_id"] == "call_r_1"

    assert "temperature" not in captured_payloads[2]

    agg_usage = router.usage_tracker.get_scope("r1-multi")
    assert agg_usage["reasoning_tokens"] == 220
    assert agg_usage["input_tokens"] == 2700
    assert agg_usage["output_tokens"] == 410
    assert agg_usage["cache_hit_tokens"] == 1100
    await router.aclose()


# ---------------------------------------------------------------------------
# 4. Streaming multi-chunk tool calls & JSON truncation recovery
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_streaming_multichunk_interleaved_tool_calls_reassembly():
    """Verify multi-chunk interleaved tool-call fragments reassemble cleanly by index."""
    settings = Settings(active_provider="deepseek", deepseek_api_key="sk-test-chunks-1234")
    router = LLMRouter(settings=settings)

    sse_lines = [
        'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_b","function":{"name":"read_","arguments":"{\\"path\\":"}}]}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","function":{"name":"list_files","arguments":"{\\"dir"}}]}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"name":"file","arguments":"\\"README.md\\"}"}}]}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ectory\\":\\"backend\\"}"}}]}}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}',
        "data: [DONE]",
    ]
    fake_resp = _FakeStreamResponse(200, sse_lines)

    async def fake_send(_req, stream=False):
        return fake_resp

    with patch.object(httpx.AsyncClient, "send", side_effect=fake_send):
        deltas = [
            d
            async for d in router.stream_events(
                [{"role": "user", "content": "inspect"}],
                model="deepseek-chat",
            )
        ]

    final = deltas[-1]
    assert final.finish_reason == "tool_calls"
    assert len(final.tool_calls) == 2

    assert final.tool_calls[0]["id"] == "call_a"
    assert final.tool_calls[0]["function"]["name"] == "list_files"
    assert final.tool_calls[0]["function"]["arguments"] == {"directory": "backend"}

    assert final.tool_calls[1]["id"] == "call_b"
    assert final.tool_calls[1]["function"]["name"] == "read_file"
    assert final.tool_calls[1]["function"]["arguments"] == {"path": "README.md"}
    await router.aclose()


@pytest.mark.asyncio
async def test_truncated_tool_call_json_recovery_and_history_sanitization():
    """Verify finish_reason='length', _json_parse_error hints, and history sanitization."""
    settings = Settings(active_provider="deepseek", deepseek_api_key="sk-test-trunc-1234")
    router = LLMRouter(settings=settings)

    sse_lines = [
        (
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_cut",'
            '"function":{"name":"write_file","arguments":"{\\"path\\":\\"backend/app/mod.py\\",\\"content\\":\\"def x():"}}]}}]}'
        ),
        'data: {"choices":[{"delta":{},"finish_reason":"length"}]}',
        "data: [DONE]",
    ]
    fake_resp = _FakeStreamResponse(200, sse_lines)

    async def fake_send(_req, stream=False):
        return fake_resp

    with patch.object(httpx.AsyncClient, "send", side_effect=fake_send):
        deltas = [
            d
            async for d in router.stream_events(
                [{"role": "user", "content": "write mod.py"}],
                model="deepseek-chat",
            )
        ]

    final = deltas[-1]
    assert final.finish_reason == "length"
    assert len(final.tool_calls) == 1
    parse_err = final.tool_calls[0]["function"]["arguments"]["_json_parse_error"]
    assert "backend/app/mod.py" in parse_err
    assert "create_file" in parse_err
    assert "append_file" in parse_err

    # Target hint extraction for file_path / name and non-file tools + non-dict JSON
    non_file = _normalize_tool_call("run_tests", '{"name":"suite_a","broken":', "call_nf")
    nf_err = non_file["function"]["arguments"]["_json_parse_error"]
    assert "suite_a" in nf_err
    assert "append_file" not in nf_err
    assert "concise" in nf_err

    arr_call = _normalize_tool_call("read_file", '["not", "an", "object"]', "call_arr")
    assert "must be a JSON object" in arr_call["function"]["arguments"]["_json_parse_error"]

    # _format_messages strips _json_parse_error completely
    formatted = OpenAICompatibleProvider._format_messages(
        [{"role": "assistant", "content": "", "tool_calls": final.tool_calls}],
        "deepseek-reasoner",
    )
    assert formatted[0]["tool_calls"][0]["function"]["arguments"] == "{}"
    assert "_json_parse_error" not in formatted[0]["tool_calls"][0]["function"]["arguments"]

    # append_tool_turn_to_history records length recovery hint without broken tool_calls
    history: list[dict] = [{"role": "user", "content": "write mod.py"}]
    append_tool_turn_to_history(
        history,
        text="",
        thinking_parts=[],
        valid_calls=[],
        tool_observations=[],
        deferred_errors=[parse_err],
        finish_reason=final.finish_reason,
    )
    assert "tool_calls" not in history[1]
    assert history[2]["role"] == "user"
    assert "finish_reason='length'" in history[2]["content"]
    assert "append_file" in history[2]["content"]
    await router.aclose()


# ---------------------------------------------------------------------------
# 5. Prefix cache cost calculation & HTTP error handling
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_name", "miss_rate", "hit_rate", "out_rate", "reasoning_tokens"),
    [
        ("deepseek-chat", 0.27, 0.027, 1.10, 0),
        ("deepseek-reasoner", 0.55, 0.055, 2.19, 40_000),
    ],
)
async def test_deepseek_prefix_cache_cost_calculation(
    model_name: str,
    miss_rate: float,
    hit_rate: float,
    out_rate: float,
    reasoning_tokens: int,
):
    """Verify prompt_cache_hit_tokens discount pricing for deepseek-chat and deepseek-reasoner."""
    settings = Settings(active_provider="deepseek", deepseek_api_key="sk-test-cache-1234")
    router = LLMRouter(settings=settings)

    sse_lines = [
        'data: {"choices":[{"delta":{"content":"Cached response."}}]}',
        json.dumps({
            "choices": [],
            "usage": {
                "prompt_tokens": 1_000_000,
                "completion_tokens": 100_000,
                "prompt_cache_hit_tokens": 800_000,
                "prompt_cache_miss_tokens": 200_000,
                "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            },
        }),
        "data: [DONE]",
    ]
    sse_lines[1] = f"data: {sse_lines[1]}"
    fake_resp = _FakeStreamResponse(200, sse_lines)

    async def fake_send(_req, stream=False):
        return fake_resp

    scope = f"cache-{model_name}"
    with patch.object(httpx.AsyncClient, "send", side_effect=fake_send):
        _ = [
            d
            async for d in router.stream_events(
                [{"role": "user", "content": "hello"}],
                model=model_name,
                usage_scope=scope,
            )
        ]

    usage = router.usage_tracker.get_scope(scope)
    assert usage["input_tokens"] == 1_000_000
    assert usage["output_tokens"] == 100_000
    assert usage["cache_hit_tokens"] == 800_000
    assert usage["cache_hit_rate"] == pytest.approx(0.8)
    assert usage["reasoning_tokens"] == reasoning_tokens

    expected_cost = round(
        (200_000 * miss_rate + 800_000 * hit_rate + 100_000 * out_rate) / 1_000_000.0,
        6,
    )
    assert usage["cost_usd"] == pytest.approx(expected_cost, rel=1e-6)
    await router.aclose()


def test_model_spec_estimate_cost_clamps_cache_hits():
    """Ensure ModelSpec.estimate_cost clamps cache_hit_tokens <= input_tokens."""
    spec = ModelSpec(
        id="deepseek-chat",
        provider="deepseek",
        display_name="DeepSeek Chat",
        context_window=1_000_000,
        input_cost_per_1m=0.27,
        output_cost_per_1m=1.10,
        cache_hit_cost_per_1m=0.027,
    )
    # cache_hit_tokens > input_tokens must clamp to input_tokens (0 uncached, 1M cached)
    cost = spec.estimate_cost(input_tokens=1_000_000, output_tokens=0, cache_hit_tokens=1_500_000)
    assert cost == pytest.approx(0.027)


@pytest.mark.asyncio
async def test_deepseek_http_429_retry_after_backoff_and_recovery():
    """Verify 429 Retry-After header drives backoff sleep and recovers on 200."""
    settings = Settings(active_provider="deepseek", deepseek_api_key="sk-test-429-1234")
    router = LLMRouter(settings=settings)
    attempts = {"count": 0}
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float):
        sleep_delays.append(delay)

    async def fake_send(_req, stream=False):
        attempts["count"] += 1
        if attempts["count"] == 1:
            return _FakeStreamResponse(429, [], headers={"Retry-After": "2.5"}, body_text="rate limited")
        return _FakeStreamResponse(
            200,
            ['data: {"choices":[{"delta":{"content":"Recovered after 429"}}]}', "data: [DONE]"],
        )

    with (
        patch.object(httpx.AsyncClient, "send", side_effect=fake_send),
        patch("app.llm.base.asyncio.sleep", side_effect=fake_sleep),
    ):
        text = "".join(
            [tok async for tok in router.chat_stream([{"role": "user", "content": "hi"}], model="deepseek-chat")]
        )

    assert attempts["count"] == 2
    assert text == "Recovered after 429"
    assert len(sleep_delays) == 1
    assert 2.5 <= sleep_delays[0] <= 3.0

    # Exhausting all retries raises LLMRateLimitError with parsed retry_after
    async def always_429(_req, stream=False):
        return _FakeStreamResponse(429, [], headers={"Retry-After": "1.5"}, body_text="still limited")

    sleep_delays.clear()
    with (
        patch.object(httpx.AsyncClient, "send", side_effect=always_429),
        patch("app.llm.base.asyncio.sleep", side_effect=fake_sleep),
    ):
        with pytest.raises(LLMRateLimitError) as exc_info:
            _ = [tok async for tok in router.chat_stream([{"role": "user", "content": "hi"}], model="deepseek-chat")]

    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after == pytest.approx(1.5)
    assert exc_info.value.retryable is True
    assert len(sleep_delays) == 3
    await router.aclose()


@pytest.mark.asyncio
async def test_deepseek_http_401_auth_error_does_not_retry():
    """Verify HTTP 401 raises LLMAuthenticationError immediately without retry."""
    settings = Settings(active_provider="deepseek", deepseek_api_key="sk-invalid-key")
    router = LLMRouter(settings=settings)
    attempts = {"count": 0}

    async def fake_send(_req, stream=False):
        attempts["count"] += 1
        return _FakeStreamResponse(401, [], body_text="Invalid API key")

    with patch.object(httpx.AsyncClient, "send", side_effect=fake_send):
        with pytest.raises(LLMAuthenticationError) as exc_info:
            _ = [tok async for tok in router.chat_stream([{"role": "user", "content": "hi"}], model="deepseek-chat")]

    assert attempts["count"] == 1
    assert exc_info.value.status_code == 401
    assert exc_info.value.provider == "deepseek"
    assert exc_info.value.retryable is False

    # Missing API key raises LLMAuthenticationError before making any HTTP call
    unconfigured_router = LLMRouter(settings=Settings(active_provider="deepseek", deepseek_api_key=""))
    with pytest.raises(LLMAuthenticationError):
        _ = [tok async for tok in unconfigured_router.chat_stream([{"role": "user", "content": "hi"}])]
    await router.aclose()
    await unconfigured_router.aclose()


@pytest.mark.asyncio
async def test_deepseek_http_503_retry_recovery_and_400_non_retryable():
    """Verify 503 retries and recovers while 400 fails immediately without retry."""
    settings = Settings(active_provider="deepseek", deepseek_api_key="sk-test-503-1234")
    router = LLMRouter(settings=settings)
    attempts = {"count": 0}
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float):
        sleep_delays.append(delay)

    async def flaky_503(_req, stream=False):
        attempts["count"] += 1
        if attempts["count"] <= 2:
            return _FakeStreamResponse(503, [], body_text="Service Unavailable")
        return _FakeStreamResponse(
            200,
            ['data: {"choices":[{"delta":{"content":"Recovered after 503"}}]}', "data: [DONE]"],
        )

    with (
        patch.object(httpx.AsyncClient, "send", side_effect=flaky_503),
        patch("app.llm.base.asyncio.sleep", side_effect=fake_sleep),
    ):
        text = "".join(
            [tok async for tok in router.chat_stream([{"role": "user", "content": "hi"}], model="deepseek-chat")]
        )

    assert attempts["count"] == 3
    assert len(sleep_delays) == 2
    assert text == "Recovered after 503"

    # Non-retryable 400 fails immediately on first attempt
    bad_req_attempts = {"count": 0}

    async def bad_request(_req, stream=False):
        bad_req_attempts["count"] += 1
        return _FakeStreamResponse(400, [], body_text="Bad Request")

    with patch.object(httpx.AsyncClient, "send", side_effect=bad_request):
        with pytest.raises(LLMError) as exc_info:
            _ = [tok async for tok in router.chat_stream([{"role": "user", "content": "hi"}], model="deepseek-chat")]

    assert bad_req_attempts["count"] == 1
    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False
    await router.aclose()


# ---------------------------------------------------------------------------
# 6. Live DeepSeek capability check (optional, skipped offline)
# ---------------------------------------------------------------------------


@pytest.mark.live
@pytest.mark.skipif(
    not (RUN_LIVE_TESTS and HAS_DEEPSEEK),
    reason="Live DeepSeek tests require LOCALFORGE_LIVE_TESTS=1 and DEEPSEEK_API_KEY",
)
@pytest.mark.asyncio
async def test_live_deepseek_capabilities_chat_and_reasoner():
    """Optional live check for deepseek-chat and deepseek-reasoner (skipped offline)."""
    settings = Settings(
        active_provider="deepseek",
        active_model="deepseek-chat",
        deepseek_api_key=_ENV_SETTINGS.deepseek_api_key,
    )
    router = LLMRouter(settings=settings)
    try:
        chat_deltas = [
            d
            async for d in router.stream_events(
                [{"role": "user", "content": "Reply with exactly: DS_CHAT_OK"}],
                model="deepseek-chat",
                temperature=0.0,
                max_tokens=32,
                usage_scope="live-ds-chat",
            )
        ]
        assert "DS_CHAT_OK" in "".join(d.text for d in chat_deltas)
        assert router.usage_tracker.get_scope("live-ds-chat")["total_tokens"] > 0

        reasoner_deltas = [
            d
            async for d in router.stream_events(
                [{"role": "user", "content": "What is 17 + 25? Reply with the number only."}],
                model="deepseek-reasoner",
                max_tokens=256,
                usage_scope="live-ds-reasoner",
            )
        ]
        assert "42" in "".join(d.text for d in reasoner_deltas)
        assert router.usage_tracker.get_scope("live-ds-reasoner")["total_tokens"] > 0
    finally:
        await router.aclose()
