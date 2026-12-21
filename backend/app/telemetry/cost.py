"""Token usage -> USD.

Prices are USD per million tokens, copied from Anthropic's published model table
(cached 2026-11-03). Update PRICES_AS_OF and the table when pricing changes.
Simplifications, stated so the audit numbers can be interpreted correctly:
- Haiku 5.5 has a higher rate for prompts over 100K tokens; our prompts are far below that.
- Cache write is priced at 1.25x input and cache read at the listed cache-read rate or 0.1x input.
"""

from __future__ import annotations

from dataclasses import dataclass

PRICES_AS_OF = "2026-11-03"


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float
    cache_write: float


def _p(inp: float, out: float, cache_read: float | None = None) -> Price:
    return Price(inp, out, cache_read if cache_read is not None else inp * 0.1, inp * 1.25)


PRICES: dict[str, Price] = {
    "claude-haiku-5-5": _p(0.10, 0.50),
    "claude-sonnet-5-5": _p(2.00, 10.00, 0.10),
    "claude-sonnet-5": _p(2.00, 10.00),
    "claude-opus-5-5": _p(4.00, 20.00, 0.20),
    "claude-opus-5": _p(5.00, 25.00),
}


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


def compute_usd(model: str, usage: Usage) -> float:
    price = PRICES.get(model)
    if price is None:
        raise KeyError(f"No price configured for model {model!r}; add it to PRICES.")
    return (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_tokens * price.cache_read
        + usage.cache_write_tokens * price.cache_write
    ) / 1_000_000
