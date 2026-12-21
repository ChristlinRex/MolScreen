from __future__ import annotations

from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from app.agent.context import LLMCallCapExceeded, RunContext
from app.agent.llm import LLMError
from app.agent.prompts import planner_system, planner_user
from app.schemas.api import ErrorInfo
from app.schemas.plan import ScreeningPlan, plan_json_schema
from app.telemetry.budget import BudgetExceeded
from app.tools import registry
from app.tools.chem.errors import ErrorClass


def ctx_of(config: RunnableConfig) -> RunContext:
    return config["configurable"]["ctx"]


def llm_failure(stage: str, e: Exception, compound: str | None = None) -> ErrorInfo:
    """Map an LLM-side exception to a taxonomy entry."""
    if isinstance(e, BudgetExceeded):
        cls = ErrorClass.BUDGET_EXCEEDED
    elif isinstance(e, LLMCallCapExceeded):
        cls = ErrorClass.BUDGET_EXCEEDED
    elif isinstance(e, LLMError) and e.kind == "refusal":
        cls = ErrorClass.INJECTION_BLOCKED
    else:
        cls = ErrorClass.LLM_UNAVAILABLE
    message = e.message if isinstance(e, LLMError) else str(e)
    return ErrorInfo(compound=compound, stage=stage, error_class=cls.value, message=message)


def _validate(plan: ScreeningPlan, max_compounds: int) -> tuple[ScreeningPlan, int]:
    """Check tool names against the registry, dedupe and cap compounds.

    Returns the cleaned plan and the number of unique compounds before capping."""
    unknown = [c for c in plan.checks if c not in registry.names()]
    if unknown:
        raise ValueError(f"unknown checks {unknown}; allowed: {registry.names()}")
    seen: set[str] = set()
    unique = []
    for c in plan.compounds:
        key = (c.kind, c.value.strip().casefold())
        if c.value.strip() and key not in seen:
            seen.add(key)
            unique.append(c)
    return plan.model_copy(update={"compounds": unique[: max(max_compounds, 0)]}), len(unique)


async def planner_node(state: dict, config: RunnableConfig) -> dict:
    ctx = ctx_of(config)
    feedback: str | None = None
    plan: ScreeningPlan | None = None
    n_unique = 0
    for attempt in range(2):  # one re-ask if the structured output fails validation
        try:
            resp = await ctx.call_llm(
                "planner",
                "planner",
                planner_system(),
                planner_user(state["query"], feedback),
                plan_json_schema(),
                title="Plan the request" if feedback is None else "Plan the request (re-asked)",
            )
        except (BudgetExceeded, LLMCallCapExceeded, LLMError) as e:
            return {"fatal": llm_failure("planner", e)}
        try:
            parsed = ScreeningPlan.model_validate_json(resp.text)
            plan, n_unique = _validate(parsed, ctx.settings.max_compounds)
            break
        except (ValidationError, ValueError) as e:
            feedback = str(e)[:300]
            ctx.trace.add(
                "planner",
                "code",
                "Plan failed validation",
                status="warn",
                detail=f"{feedback} Asking the model once more." if attempt == 0 else feedback,
            )
    if plan is None:
        return {
            "fatal": ErrorInfo(
                stage="planner",
                error_class=ErrorClass.SCHEMA_ERROR.value,
                message="The planner did not return a valid plan.",
            )
        }

    ctx.trace.add(
        "planner",
        "guardrail",
        "Scope and injection screen",
        status="ok" if plan.in_scope else "error",
        detail=(
            "In scope: a request to screen compounds."
            if plan.in_scope
            else f"Blocked ({plan.refusal_reason}): {plan.message or 'out of scope'}"
        ),
        data={"in_scope": plan.in_scope, "refusal_reason": plan.refusal_reason},
    )
    if not plan.in_scope:
        cls = (
            ErrorClass.INJECTION_BLOCKED
            if plan.refusal_reason == "injection_attempt"
            else ErrorClass.OFF_TOPIC
        )
        msg = plan.message or "This assistant only screens drug-like compounds."
        return {
            "plan": plan,
            "fatal": ErrorInfo(stage="planner", error_class=cls.value, message=msg),
        }

    if not plan.compounds:
        return {
            "plan": plan,
            "fatal": ErrorInfo(
                stage="planner",
                error_class=ErrorClass.SCHEMA_ERROR.value,
                message="No compounds could be identified in the request.",
            ),
        }

    warnings: list[str] = []
    if not plan.checks:
        plan = plan.model_copy(update={"checks": registry.names()})
        warnings.append("No specific check could be inferred; all checks were run.")
    if n_unique > ctx.settings.max_compounds:
        warnings.append(f"Only the first {ctx.settings.max_compounds} of {n_unique} compounds were screened.")
    not_run = [c for c in registry.names() if c not in plan.checks]
    ctx.trace.add(
        "planner",
        "code",
        "Validate the plan against the tool registry",
        detail=plan.checks_rationale or "",
        data={
            "compounds": [c.value for c in plan.compounds],
            "checks_run": plan.checks,
            "checks_not_run": not_run,
            "rank": plan.rank,
            "tool_names_valid": True,
            "duplicates_removed_and_capped_to": ctx.settings.max_compounds,
        },
    )
    for w in warnings:
        ctx.trace.add("planner", "guardrail", "Plan adjusted", status="warn", detail=w)
    return {"plan": plan, "warnings": warnings}
