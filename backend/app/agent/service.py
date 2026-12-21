"""Runs the graph for one request and assembles the public response."""

from __future__ import annotations

import logging
import uuid

from app.agent.context import RunContext
from app.agent.graph import build_graph
from app.agent.llm import LLMClient
from app.agent.nodes.finalize import ordered_outcomes
from app.config import Settings
from app.schemas.api import ErrorInfo, ScreenResponse
from app.telemetry.budget import DailyBudget
from app.telemetry.meter import RunMeter
from app.tools.chem.errors import ErrorClass
from app.tools.pubchem import PubChemClient

log = logging.getLogger("molscreen")


class ScreeningService:
    def __init__(self, settings: Settings, llm: LLMClient, pubchem: PubChemClient, budget: DailyBudget):
        self.settings = settings
        self.llm = llm
        self.pubchem = pubchem
        self.budget = budget
        self.graph = build_graph()

    async def run(self, query: str) -> ScreenResponse:
        request_id = uuid.uuid4().hex[:12]
        meter = RunMeter()
        calls_before = self.pubchem.http_calls
        ctx = RunContext(self.settings, self.llm, self.pubchem, meter, self.budget, request_id)
        self._trace_intake(ctx, query)
        try:
            state = await self.graph.ainvoke(
                {"query": query.strip(), "outcomes": []},
                config={"configurable": {"ctx": ctx}},
            )
        except Exception:  # last-resort guard: the API must return a structured error, not a 500
            log.exception("graph failure request_id=%s", request_id)
            return ScreenResponse(
                request_id=request_id,
                status="failed",
                message="Unexpected internal error while screening.",
                errors=[
                    ErrorInfo(
                        stage="graph",
                        error_class=ErrorClass.SCHEMA_ERROR.value,
                        message="Unexpected internal error.",
                    )
                ],
                telemetry=meter.snapshot(self.pubchem.http_calls - calls_before),
                trace=ctx.trace.events,
            )

        outcomes = ordered_outcomes(state)
        errors: list[ErrorInfo] = []
        if state.get("fatal"):
            errors.append(state["fatal"])
        for o in outcomes:
            errors.extend(o.errors)
        errors.extend(state.get("synth_errors", []))

        fatal = state.get("fatal")
        ok = [o for o in outcomes if o.status == "ok"]
        if fatal or not ok:
            status = "failed"
        elif len(ok) < len(outcomes):
            status = "partial"
        else:
            status = "ok"
        message = fatal.message if fatal else None
        if not fatal and not ok:
            message = "None of the requested compounds could be screened."

        return ScreenResponse(
            request_id=request_id,
            status=status,
            message=message,
            plan=state.get("plan"),
            compounds=outcomes,
            ranking=state.get("ranking", []),
            synthesis=state.get("synthesis"),
            errors=errors,
            telemetry=meter.snapshot(self.pubchem.http_calls - calls_before),
            trace=ctx.trace.events,
        )

    def _trace_intake(self, ctx: RunContext, query: str) -> None:
        """Record the guardrails that ran before the graph started.

        Reaching this point means the password check and the rate limiter (both enforced by the
        route) already passed, so they are reported as passed here."""
        s = self.settings
        t = ctx.trace
        t.add(
            "intake",
            "guardrail",
            "Password check",
            detail="Shared password verified (constant-time compare).",
        )
        t.add(
            "intake",
            "guardrail",
            "Rate limit",
            detail=f"Within {s.rate_limit_screen} per client address.",
            data={"limit": s.rate_limit_screen},
        )
        t.add(
            "intake",
            "guardrail",
            "Input limits",
            detail=(
                f"{len(query.strip())} of {s.max_query_chars} characters; "
                f"at most {s.max_compounds} compounds per request."
            ),
            data={"max_query_chars": s.max_query_chars, "max_compounds": s.max_compounds},
        )
        spent = self.budget.spent
        t.add(
            "intake",
            "guardrail",
            "Spend limits",
            detail=(
                f"${spent:.4f} of ${self.budget.limit:.2f} daily budget used; "
                f"at most {s.max_llm_calls_per_request} LLM calls per request and "
                f"{s.max_repair_attempts} repair attempts per compound."
            ),
            data={
                "daily_budget_usd": self.budget.limit,
                "spent_today_usd": round(spent, 6),
                "max_llm_calls": s.max_llm_calls_per_request,
                "max_repair_attempts": s.max_repair_attempts,
            },
        )
