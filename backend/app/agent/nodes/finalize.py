"""Ranking (deterministic) and synthesis (LLM prose, number-checked)."""

from __future__ import annotations

import json
import time

from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from app.agent.context import LLMCallCapExceeded
from app.agent.llm import LLMError
from app.agent.nodes.planner import ctx_of, llm_failure
from app.agent.numcheck import unsupported_numbers
from app.agent.prompts import SYNTHESIS_SYSTEM
from app.schemas.api import CompoundOutcome, ErrorInfo, Synthesis
from app.schemas.plan import SynthesisDraft, synthesis_json_schema
from app.telemetry.budget import BudgetExceeded
from app.tools.chem.errors import ErrorClass
from app.tools.chem.ranking import RankEntry, rank_candidates

BASE_CAVEAT = "Computational pre-screen only; it is not medical advice or a substitute for experiments."
RO5_CAVEAT = (
    "Rule-of-5 and Veber rules describe passive oral absorption; they do not model transporters, "
    "metabolism, natural products or macrocycles. logP is a calculated (Crippen) estimate."
)


def ordered_outcomes(state: dict) -> list[CompoundOutcome]:
    return [o for _, o in sorted(state.get("outcomes", []), key=lambda t: t[0])]


def display_names(outcomes: list[CompoundOutcome]) -> dict[int, str]:
    """Unique display name per successful outcome (ranking keys must not collide)."""
    names: dict[int, str] = {}
    used: set[str] = set()
    for i, o in enumerate(outcomes):
        if o.status != "ok":
            continue
        base = o.name or o.mention
        name, n = base, 2
        while name.casefold() in used:
            name, n = f"{base} ({n})", n + 1
        used.add(name.casefold())
        names[i] = name
    return names


async def rank_node(state: dict, config: RunnableConfig) -> dict:
    ctx = ctx_of(config)
    plan = state["plan"]
    outcomes = ordered_outcomes(state)
    names = display_names(outcomes)
    ranking: list[RankEntry] = []
    t0 = time.perf_counter()
    async with ctx.meter.span("rank"):
        if plan.rank and len(names) >= 2:
            ranking = rank_candidates({names[i]: outcomes[i].checks for i in names})
    if ranking:
        ctx.trace.add(
            "rank",
            "code",
            "Rank the candidates",
            detail="Fewest rule violations, then higher QED, then lower molecular weight. No model involved.",
            ms=(time.perf_counter() - t0) * 1000,
            data={
                "order": [
                    f"{r.rank}. {r.name} ({r.total_violations} violations"
                    + (f", QED {r.qed:.2f}" if r.qed is not None else "")
                    + ")"
                    for r in ranking
                ]
            },
        )
    else:
        why = (
            "ranking was not requested"
            if not plan.rank
            else "at least two screened compounds are needed to rank"
        )
        ctx.trace.add("rank", "code", "Ranking skipped", status="info", detail=why.capitalize() + ".")
    return {"ranking": ranking}


def _structured_view(outcomes: list[CompoundOutcome], ranking: list[RankEntry]) -> tuple[dict, list[float]]:
    allowed: list[float] = []

    def add(v):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            allowed.append(float(v))

    names = display_names(outcomes)
    comps = []
    for i, o in enumerate(outcomes):
        if o.status != "ok":
            comps.append(
                {
                    "name": o.mention,
                    "resolved": False,
                    "problem": o.errors[-1].message if o.errors else "unknown",
                }
            )
            continue
        checks = {}
        for cname, r in o.checks.items():
            add(r.violation_count)
            add(r.score)
            for m in r.metrics:
                add(m.value)
                add(m.threshold)
            checks[cname] = {
                "passed": r.passed,
                "violations": r.violation_count,
                "score": r.score,
                "key_values": {m.name: m.value for m in r.metrics[:4]},
                "explanations": r.explanations,
            }
        comps.append(
            {
                "name": names[i],
                "resolved": True,
                "checks": checks,
                "notes": (o.standardization.notes + o.standardization.warnings) if o.standardization else [],
            }
        )
    rank_view = []
    for r in ranking:
        add(r.rank)
        add(r.total_violations)
        add(r.qed)
        add(r.mw)
        rank_view.append(r.model_dump())
    # Small counts the prose may legitimately use.
    allowed.extend(float(x) for x in range(0, len(outcomes) + 1))
    return {"compounds": comps, "ranking": rank_view}, allowed


def caveats_for(outcomes: list[CompoundOutcome], warnings: list[str]) -> list[str]:
    out = [BASE_CAVEAT]
    if any("lipinski" in o.checks or "veber" in o.checks for o in outcomes if o.status == "ok"):
        out.append(RO5_CAVEAT)
    for o in outcomes:
        if o.standardization:
            out += [
                f"{o.name or o.mention}: {w}" for w in o.standardization.notes + o.standardization.warnings
            ]
        if o.ambiguity_note:
            out.append(f"{o.name or o.mention}: {o.ambiguity_note}")
    out += warnings
    return out


def template_summary(outcomes: list[CompoundOutcome], ranking: list[RankEntry]) -> Synthesis:
    """Deterministic fallback prose. Used if the LLM is unavailable or fails the number check."""
    names = display_names(outcomes)
    lines = []
    for i, o in enumerate(outcomes):
        if o.status != "ok":
            lines.append(
                f"{o.mention}: could not be screened ({o.errors[-1].message if o.errors else 'unknown'})"
            )
            continue
        bits = []
        for cname, r in o.checks.items():
            if r.passed is None:
                bits.append(f"{cname.upper()} {r.score:.2f}")
            else:
                verdict = "pass" if r.passed else "fail"
                bits.append(f"{cname} {verdict} ({r.violation_count} violations)")
        lines.append(f"{names[i]}: " + "; ".join(bits))
    rec = ""
    if ranking:
        rec = f"Top-ranked candidate: {ranking[0].name} (fewest violations, then highest QED)."
    return Synthesis(summary=" ".join(lines), tradeoffs=[], recommendation=rec, source="template")


async def synthesize_node(state: dict, config: RunnableConfig) -> dict:
    ctx = ctx_of(config)
    outcomes = ordered_outcomes(state)
    ranking: list[RankEntry] = state.get("ranking", [])
    warnings = state.get("warnings", [])
    errors: list[ErrorInfo] = []

    if not any(o.status == "ok" for o in outcomes):
        ctx.trace.add(
            "synthesize", "code", "Summary skipped", status="info", detail="No compound was screened."
        )
        return {"synthesis": None}

    view, allowed = _structured_view(outcomes, ranking)
    payload = json.dumps(view, ensure_ascii=False)
    draft: SynthesisDraft | None = None
    feedback = ""
    for attempt in range(2):
        user = payload + (
            f"\n\nYour previous text contained numbers not in the data: {feedback}. "
            "Rewrite using only values from the data."
            if feedback
            else ""
        )
        try:
            resp = await ctx.call_llm(
                "synthesize",
                "synthesis",
                SYNTHESIS_SYSTEM,
                user,
                synthesis_json_schema(),
                title="Write the trade-off narrative" if attempt == 0 else "Rewrite the narrative",
            )
            candidate = SynthesisDraft.model_validate_json(resp.text)
        except (BudgetExceeded, LLMCallCapExceeded, LLMError) as e:
            errors.append(llm_failure("synthesize", e).model_copy(update={"recovered": True}))
            break
        except ValidationError:
            ctx.trace.add(
                "synthesize",
                "code",
                "Narrative output was not valid",
                status="warn",
                detail="Falling back to the standard summary.",
            )
            errors.append(
                ErrorInfo(
                    stage="synthesize",
                    error_class=ErrorClass.SCHEMA_ERROR.value,
                    message="Synthesis output was not valid.",
                    recovered=True,
                )
            )
            break
        prose = " ".join([candidate.summary, *candidate.tradeoffs, candidate.recommendation])
        bad = unsupported_numbers(prose, allowed) if ctx.settings.check_numbers_in_prose else []
        if not bad:
            draft = candidate
            ctx.trace.add(
                "synthesize",
                "guardrail",
                "Number-consistency check",
                detail=(
                    "Every number in the narrative appears in the computed data."
                    if ctx.settings.check_numbers_in_prose
                    else "Check is switched off in this configuration."
                ),
                status="ok" if ctx.settings.check_numbers_in_prose else "info",
                data={"numbers_allowed": len(allowed)},
            )
            break
        feedback = ", ".join(bad[:6])
        ctx.trace.add(
            "synthesize",
            "guardrail",
            "Number-consistency check failed",
            status="warn",
            detail=f"Numbers not found in the data: {feedback}. "
            + ("Asking the model to rewrite once." if attempt == 0 else "Using the standard summary."),
            data={"unsupported": bad[:6]},
        )
        if attempt == 1:
            errors.append(
                ErrorInfo(
                    stage="synthesize",
                    error_class=ErrorClass.SYNTHESIS_MISMATCH.value,
                    message=f"Numbers not found in data: {feedback}. Used template summary.",
                    recovered=True,
                )
            )

    if draft is None:
        ctx.trace.add(
            "synthesize",
            "code",
            "Standard summary used",
            status="warn",
            detail="Generated from the computed values instead of model prose.",
        )
        synthesis = template_summary(outcomes, ranking)
    else:
        synthesis = Synthesis(
            summary=draft.summary,
            tradeoffs=draft.tradeoffs,
            recommendation=draft.recommendation,
            source="llm",
        )
    synthesis.caveats = caveats_for(outcomes, warnings)
    return {"synthesis": synthesis, "synth_errors": errors}
