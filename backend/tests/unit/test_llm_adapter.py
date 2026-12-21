"""AnthropicLLM against a mocked transport (the SDK uses httpx2, so respx cannot intercept it)."""

import json

import httpx2
import pytest

from app.agent.context import RunContext
from app.agent.llm import AnthropicLLM, LLMError
from app.telemetry.budget import DailyBudget
from app.telemetry.cost import Usage, compute_usd
from app.telemetry.meter import RunMeter
from tests.conftest import ScriptedLLM, make_settings

SCHEMA = {
    "type": "object",
    "properties": {"x": {"type": "string"}},
    "required": ["x"],
    "additionalProperties": False,
}


def message(text='{"x":"y"}', stop_reason="end_turn", **usage):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 120, "output_tokens": 30, **usage},
    }


def make_llm(handler, **kw):
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    return AnthropicLLM(api_key="test-key", max_retries=0, http_client=client, **kw)


async def call(llm, **over):
    args = dict(
        model="claude-haiku-5-5", system="sys", user="usr", max_tokens=500, schema=SCHEMA, effort="low"
    )
    args.update(over)
    return await llm.complete(**args)


async def test_request_shape_and_usage_parsing():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["key"] = request.headers.get("x-api-key") or request.headers.get("authorization", "")
        return httpx2.Response(200, json=message(cache_creation_input_tokens=7, cache_read_input_tokens=11))

    resp = await call(make_llm(handler))
    body = seen["body"]
    assert body["model"] == "claude-haiku-5-5" and body["max_tokens"] == 500
    assert body["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": SCHEMA},
    }
    # Forced tool_choice and sampling params are rejected by the 5.5 models: never send them.
    assert not {"tool_choice", "temperature", "top_p", "top_k", "thinking"} & set(body)
    assert "test-key" in seen["key"]  # SDK 2.x sends it as a Bearer credential
    assert resp.text == '{"x":"y"}'
    assert resp.usage == Usage(input_tokens=120, output_tokens=30, cache_read_tokens=11, cache_write_tokens=7)


@pytest.mark.parametrize(
    ("status", "kind"), [(401, "auth"), (429, "rate_limit"), (400, "bad_request"), (500, "unavailable")]
)
async def test_http_errors_are_mapped(status, kind):
    def handler(request):
        return httpx2.Response(status, json={"type": "error", "error": {"type": "x", "message": "boom"}})

    with pytest.raises(LLMError) as e:
        await call(make_llm(handler))
    assert e.value.kind == kind


async def test_missing_credentials_become_a_clear_error(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    llm = AnthropicLLM(api_key=None, max_retries=0)
    with pytest.raises(LLMError) as e:
        await call(llm)
    assert e.value.kind == "auth" and "not configured" in e.value.message


async def test_refusal_and_truncation_carry_billed_usage():
    def refusal(request):
        return httpx2.Response(200, json=message("", stop_reason="refusal"))

    with pytest.raises(LLMError) as e:
        await call(make_llm(refusal))
    assert e.value.kind == "refusal" and e.value.usage.input_tokens == 120

    def truncated(request):
        return httpx2.Response(200, json=message('{"x":', stop_reason="max_tokens"))

    with pytest.raises(LLMError) as e:
        await call(make_llm(truncated))
    assert e.value.kind == "truncated" and e.value.usage.output_tokens == 30


async def test_failed_but_billed_calls_are_still_charged():
    class Truncating(ScriptedLLM):
        async def complete(self, **kw):
            raise LLMError("truncated", "cut off", Usage(input_tokens=1000, output_tokens=500))

    ctx = RunContext(make_settings(), Truncating(), None, RunMeter(), DailyBudget(10.0), "req")
    with pytest.raises(LLMError):
        await ctx.call_llm("planner", "planner", "s", "u", SCHEMA)
    expected = compute_usd("claude-haiku-5-5", Usage(input_tokens=1000, output_tokens=500))
    assert ctx.meter.llm_calls == 1
    assert ctx.meter.usd == pytest.approx(expected)
    assert ctx.budget.spent == pytest.approx(expected)
