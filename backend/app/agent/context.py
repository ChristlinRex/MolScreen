"""Per-request runtime context: dependencies plus the guarded LLM entry point."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from app.agent.llm import LLMClient, LLMError, LLMResponse
from app.config import Settings
from app.schemas.api import ErrorInfo, LLMTrace
from app.telemetry.budget import BudgetExceeded, DailyBudget
from app.telemetry.cost import Usage
from app.telemetry.meter import RunMeter
from app.telemetry.trace import Tracer, clip
from app.tools.pubchem import PubChemClient


class LLMCallCapExceeded(Exception):
    pass


@dataclass
class RunContext:
    settings: Settings
    llm: LLMClient
    pubchem: PubChemClient
    meter: RunMeter
    budget: DailyBudget
    request_id: str
    errors: list[ErrorInfo] = field(default_factory=list)
    trace: Tracer = field(default_factory=Tracer)

    async def call_llm(
        self,
        node: str,
        role: str,
        system: str,
        user: str,
        schema: dict,
        *,
        title: str = "",
        compound: str | None = None,
    ) -> LLMResponse:
        """Every LLM call goes through here so the caps and telemetry cannot be bypassed.

        Raises BudgetExceeded / LLMCallCapExceeded before spending anything, LLMError on failure.
        Each call, allowed or blocked, leaves an event in the trace.
        """
        s = self.settings
        title = title or f"{node} call"
        if self.meter.llm_calls >= s.max_llm_calls_per_request:
            self.trace.add(
                node,
                "guardrail",
                "Per-request LLM call cap reached",
                status="error",
                detail=f"{self.meter.llm_calls} of {s.max_llm_calls_per_request} calls used; call blocked.",
                compound=compound,
            )
            raise LLMCallCapExceeded(f"Per-request LLM call cap ({s.max_llm_calls_per_request}).")
        try:
            self.budget.check()  # raises BudgetExceeded
        except BudgetExceeded:
            self.trace.add(
                node,
                "guardrail",
                "Daily budget exhausted",
                status="error",
                detail=f"Limit ${self.budget.limit:.2f} reached; call blocked before spending.",
                compound=compound,
            )
            raise

        if role == "synthesis":
            model, effort, max_tokens = (
                s.synthesis_model,
                s.synthesis_effort,
                s.synthesis_max_tokens,
            )
        else:  # planner and repair share the cheap model
            model, effort, max_tokens = s.planner_model, s.planner_effort, s.planner_max_tokens

        t0 = time.perf_counter()

        def llm_trace(usage, usd: float, response: str, stop: str | None) -> LLMTrace:
            return LLMTrace(
                model=model,
                effort=effort,
                max_tokens=max_tokens,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                usd=round(usd, 6),
                stop_reason=stop,
                system=clip(system),
                user=clip(user),
                response=clip(response),
            )

        try:
            async with self.meter.span(node):
                resp = await self.llm.complete(
                    model=model,
                    system=system,
                    user=user,
                    max_tokens=max_tokens,
                    schema=schema,
                    effort=effort,
                )
        except LLMError as e:
            usd = 0.0
            if e.usage is not None:  # billed even though the call failed
                usd = self.meter.record_llm(node, model, e.usage)
                self.budget.add(usd)
            self.trace.add(
                node,
                "llm",
                title,
                status="error",
                detail=f"{e.kind}: {e.message}",
                compound=compound,
                ms=(time.perf_counter() - t0) * 1000,
                llm=llm_trace(e.usage or Usage(), usd, "", None),
            )
            raise
        usd = self.meter.record_llm(node, model, resp.usage)
        self.budget.add(usd)
        self.trace.add(
            node,
            "llm",
            title,
            compound=compound,
            ms=(time.perf_counter() - t0) * 1000,
            llm=llm_trace(resp.usage, usd, resp.text, resp.stop_reason),
        )
        return resp


__all__ = ["RunContext", "LLMCallCapExceeded", "BudgetExceeded"]
