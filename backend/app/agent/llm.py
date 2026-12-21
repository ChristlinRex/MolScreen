"""Thin LLM adapter. The graph depends only on the `LLMClient` protocol, so tests use a scripted
fake and a different provider can be swapped in for comparison runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import anthropic

from app.telemetry.cost import Usage

LLMErrorKind = Literal["refusal", "truncated", "rate_limit", "auth", "unavailable", "bad_request"]


class LLMError(Exception):
    def __init__(self, kind: LLMErrorKind, message: str, usage: Usage | None = None):
        super().__init__(message)
        self.kind = kind
        self.message = message
        # Tokens billed for a call that still failed (refusal, truncation); must be charged.
        self.usage = usage


@dataclass
class LLMResponse:
    text: str
    usage: Usage
    model: str
    stop_reason: str | None = None
    request_id: str | None = None


class LLMClient(Protocol):
    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        schema: dict,
        effort: str,
    ) -> LLMResponse: ...


class AnthropicLLM:
    """Structured-output calls via `output_config.format` (json_schema).

    Forced `tool_choice` is rejected by the 5.5 models, so structured outputs are the
    supported way to get schema-valid JSON. The SDK already retries 429/5xx/connection errors
    (max_retries), so no extra retry loop is written here.
    """

    def __init__(
        self,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 2,
        http_client=None,  # injectable for tests
    ):
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key, timeout=timeout_s, max_retries=max_retries, http_client=http_client
        )

    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        schema: dict,
        effort: str,
    ) -> LLMResponse:
        try:
            resp = await self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={
                    "effort": effort,
                    "format": {"type": "json_schema", "schema": schema},
                },
            )
        except TypeError as e:
            # The SDK raises a bare TypeError when no credentials are configured at all.
            if "authentication method" in str(e):
                raise LLMError("auth", "LLM credentials are not configured.") from e
            raise
        except anthropic.AuthenticationError as e:
            raise LLMError("auth", "LLM credentials were rejected.") from e
        except anthropic.RateLimitError as e:
            raise LLMError("rate_limit", "LLM provider rate limit reached.") from e
        except anthropic.BadRequestError as e:
            raise LLMError("bad_request", f"LLM request rejected: {e.message}") from e
        except (anthropic.APIConnectionError, anthropic.APIStatusError) as e:
            raise LLMError("unavailable", f"LLM provider unavailable: {type(e).__name__}") from e

        u = resp.usage
        usage = Usage(
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
        )
        if resp.stop_reason == "refusal":
            raise LLMError("refusal", "The model declined this request.", usage)
        if resp.stop_reason == "max_tokens":
            raise LLMError("truncated", "The model output was cut off (max_tokens).", usage)

        text = next((b.text for b in resp.content if b.type == "text"), "")
        return LLMResponse(
            text=text,
            usage=usage,
            model=model,
            stop_reason=resp.stop_reason,
            request_id=getattr(resp, "_request_id", None),
        )
