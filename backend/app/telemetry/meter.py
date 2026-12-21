"""Per-request telemetry collector."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from app.schemas.api import NodeSpan, Telemetry
from app.telemetry.cost import Usage, compute_usd


class RunMeter:
    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self._nodes: dict[str, NodeSpan] = {}
        self._models: list[str] = []
        self.llm_calls = 0
        self.usage = Usage()
        self.usd = 0.0

    def _node(self, name: str) -> NodeSpan:
        return self._nodes.setdefault(name, NodeSpan(node=name))

    @asynccontextmanager
    async def span(self, node: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            span = self._node(node)
            span.calls += 1
            span.latency_ms += (time.perf_counter() - start) * 1000

    def record_llm(self, node: str, model: str, usage: Usage) -> float:
        usd = compute_usd(model, usage)
        self.llm_calls += 1
        self.usd += usd
        self.usage.input_tokens += usage.input_tokens
        self.usage.output_tokens += usage.output_tokens
        self.usage.cache_read_tokens += usage.cache_read_tokens
        self.usage.cache_write_tokens += usage.cache_write_tokens
        if model not in self._models:
            self._models.append(model)
        span = self._node(node)
        span.llm_calls += 1
        span.input_tokens += usage.input_tokens
        span.output_tokens += usage.output_tokens
        span.usd += usd
        return usd

    def snapshot(self, pubchem_calls: int = 0) -> Telemetry:
        return Telemetry(
            llm_calls=self.llm_calls,
            input_tokens=self.usage.input_tokens,
            output_tokens=self.usage.output_tokens,
            cache_read_tokens=self.usage.cache_read_tokens,
            cache_write_tokens=self.usage.cache_write_tokens,
            usd=round(self.usd, 6),
            latency_ms=round((time.perf_counter() - self._t0) * 1000, 1),
            pubchem_calls=pubchem_calls,
            models=list(self._models),
            per_node=[
                s.model_copy(update={"latency_ms": round(s.latency_ms, 1), "usd": round(s.usd, 6)})
                for s in self._nodes.values()
            ],
        )
