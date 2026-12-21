"""Per-compound flow: resolve -> (repair -> resolve)* -> screen, as its own LangGraph subgraph.

The repair edge is a LangGraph conditional edge. Only error classes an LLM can plausibly fix are
routed to it, bounded by `max_repair_attempts` per compound and the per-request LLM call cap.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from app.agent.context import LLMCallCapExceeded
from app.agent.llm import LLMError
from app.agent.nodes.planner import ctx_of, llm_failure
from app.agent.prompts import REPAIR_SYSTEM, repair_user
from app.schemas.api import CompoundOutcome, ErrorInfo
from app.schemas.plan import CompoundRef, RepairDecision, repair_json_schema
from app.telemetry.budget import BudgetExceeded
from app.tools import registry
from app.tools.chem.draw import mol_to_svg
from app.tools.chem.errors import ChemError, ErrorClass
from app.tools.chem.standardize import StandardizedMol, standardize
from app.tools.pubchem import Resolved

# Errors an LLM can plausibly repair by correcting a compound NAME. A malformed SMILES is deliberately
# excluded: the model could only guess which structure was meant, and screening a guess would answer a
# question the user did not ask. It is reported as invalid_smiles instead.
REPAIRABLE = {ErrorClass.NOT_FOUND, ErrorClass.AMBIGUOUS}


class CompoundState(TypedDict, total=False):
    index: int
    ref: CompoundRef
    checks: list[str]
    kind: str
    value: str
    attempts: int
    tried: list[dict]
    errors: list[ErrorInfo]
    error: ChemError | None
    suggestions: list[str]
    resolved: Resolved | None
    sm: StandardizedMol | None
    via: str
    gave_up: bool
    outcome: CompoundOutcome | None


def _display_name(term: str) -> str:
    """PubChem titles can be awkward ("Ibuprofen, (+-)-"); show the term that resolved instead."""
    term = term.strip()
    return term.title() if term.islower() else term


def _err_info(ref: CompoundRef, stage: str, e: ChemError) -> ErrorInfo:
    return ErrorInfo(compound=ref.mention, stage=stage, error_class=e.error_class.value, message=e.message)


async def resolve_node(state: CompoundState, config: RunnableConfig) -> dict[str, Any]:
    ctx = ctx_of(config)
    ref = state["ref"]
    kind, value = state["kind"], state["value"]
    attempt = state["attempts"] + 1
    resolved: Resolved | None = None
    stage = "resolve"
    t0 = t1 = time.perf_counter()
    async with ctx.meter.span("resolve"):
        try:
            if kind == "smiles":
                smiles, via = value, "input_smiles"
                ctx.trace.add(
                    "resolve",
                    "code",
                    "Use the SMILES as given",
                    detail="Structure supplied directly; no lookup needed.",
                    compound=ref.mention,
                    data={"attempt": attempt, "kind": kind},
                )
            else:
                resolved = await ctx.pubchem.resolve_name(
                    value, use_fallbacks=ctx.settings.deterministic_fallbacks
                )
                smiles, via = resolved.smiles, resolved.via
                ctx.trace.add(
                    "resolve",
                    "tool",
                    "Look up in PubChem",
                    detail=f"“{value}” matched via {via.replace('_', ' ')}: CID {resolved.cid}.",
                    compound=ref.mention,
                    ms=(time.perf_counter() - t0) * 1000,
                    data={
                        "attempt": attempt,
                        "searched": value,
                        "via": via,
                        "cid": resolved.cid,
                        "matches": resolved.candidates,
                        "smiles": resolved.smiles,
                    },
                )
            stage = "standardize"
            t1 = time.perf_counter()
            sm = await asyncio.to_thread(standardize, smiles)
            ctx.trace.add(
                "resolve",
                "code",
                "Standardize to the parent molecule",
                detail="; ".join(sm.info.notes) or "Already a single organic molecule; nothing stripped.",
                compound=ref.mention,
                ms=(time.perf_counter() - t1) * 1000,
                data={
                    "input_smiles": sm.info.input_smiles,
                    "parent_smiles": sm.info.parent_smiles,
                    "notes": sm.info.notes,
                    "warnings": sm.info.warnings,
                },
            )
        except ChemError as e:
            repairable = e.error_class in REPAIRABLE
            ctx.trace.add(
                "resolve",
                "tool" if stage == "resolve" and kind != "smiles" else "code",
                "Look up in PubChem" if stage == "resolve" and kind != "smiles" else "Standardize failed",
                status="warn" if repairable else "error",
                detail=e.message,
                compound=ref.mention,
                ms=(time.perf_counter() - (t1 if stage == "standardize" else t0)) * 1000,
                data={
                    "attempt": attempt,
                    "searched": value,
                    "error_class": e.error_class.value,
                    "suggestions": list(getattr(e, "suggestions", []))[:5],
                },
            )
            return {
                "error": e,
                "suggestions": getattr(e, "suggestions", []),
                "tried": state["tried"] + [{"kind": kind, "value": value, "error": e.message}],
                "errors": state["errors"] + [_err_info(ref, "resolve", e)],
                "resolved": None,
                "sm": None,
            }
    return {"error": None, "resolved": resolved, "sm": sm, "via": via}


def route_after_resolve(state: CompoundState, config: RunnableConfig) -> str:
    err = state.get("error")
    if err is None:
        return "screen"
    ctx = ctx_of(config)
    cap = ctx.settings.max_repair_attempts
    ref = state["ref"]
    if err.error_class in REPAIRABLE and state["attempts"] < cap:
        ctx.trace.add(
            "resolve",
            "guardrail",
            "Error taxonomy: send to repair",
            status="info",
            detail=(
                f"{err.error_class.value} can be fixed by correcting the input. "
                f"Repair attempt {state['attempts'] + 1} of {cap}."
            ),
            compound=ref.mention,
            data={"route": "repair", "error_class": err.error_class.value},
        )
        return "repair"
    if err.error_class in REPAIRABLE:
        reason = f"repair cap of {cap} reached"
    elif err.error_class == ErrorClass.INVALID_SMILES:
        reason = (
            "a malformed structure cannot be corrected without guessing which molecule was meant, "
            "so it is reported as invalid and no model call is spent"
        )
    else:
        reason = (
            f"{err.error_class.value.replace('_', ' ')} cannot be fixed by rewording, "
            "so no model call is spent"
        )
    ctx.trace.add(
        "resolve",
        "guardrail",
        "Error taxonomy: stop",
        status="warn",
        detail=reason[0].upper() + reason[1:] + ".",
        compound=ref.mention,
        data={"route": "fail", "error_class": err.error_class.value},
    )
    return "fail"


async def repair_node(state: CompoundState, config: RunnableConfig) -> dict[str, Any]:
    ctx = ctx_of(config)
    ref = state["ref"]
    attempts = state["attempts"] + 1
    cap = ctx.settings.max_repair_attempts
    try:
        resp = await ctx.call_llm(
            "repair",
            "repair",
            REPAIR_SYSTEM,
            repair_user(ref.mention, state["tried"], state.get("suggestions", [])),
            repair_json_schema(),
            title=f"Repair attempt {attempts} of {cap}",
            compound=ref.mention,
        )
        decision = RepairDecision.model_validate_json(resp.text)
    except (BudgetExceeded, LLMCallCapExceeded, LLMError) as e:
        return {
            "attempts": attempts,
            "gave_up": True,
            "errors": state["errors"] + [llm_failure("repair", e, ref.mention)],
        }
    except ValidationError:
        ctx.trace.add(
            "repair",
            "code",
            "Repair output was not valid",
            status="error",
            compound=ref.mention,
            data={"route": "fail"},
        )
        return {"attempts": attempts, "gave_up": True}

    if decision.action == "retry" and decision.kind == "smiles":
        ctx.trace.add(
            "repair",
            "guardrail",
            "Model-written structure rejected",
            status="warn",
            detail="The model may correct a compound name but never supplies a structure itself.",
            compound=ref.mention,
            data={"route": "fail"},
        )
        return {"attempts": attempts, "gave_up": True}

    already = {(t["kind"], t["value"].strip().casefold()) for t in state["tried"]}
    if decision.action == "give_up" or not decision.value.strip():
        ctx.trace.add(
            "repair",
            "code",
            "Model gave up",
            status="warn",
            detail=decision.note or "No better candidate.",
            compound=ref.mention,
            data={"route": "fail"},
        )
        return {"attempts": attempts, "gave_up": True}
    if (decision.kind, decision.value.strip().casefold()) in already:
        ctx.trace.add(
            "repair",
            "guardrail",
            "Repeated suggestion rejected",
            status="warn",
            detail=f"“{decision.value.strip()}” was already tried; stopping instead of looping.",
            compound=ref.mention,
            data={"route": "fail"},
        )
        return {"attempts": attempts, "gave_up": True}
    ctx.trace.add(
        "repair",
        "code",
        f"Retry with “{decision.value.strip()}”",
        detail=decision.note,
        compound=ref.mention,
        data={"route": "resolve", "kind": decision.kind, "value": decision.value.strip()},
    )
    return {
        "attempts": attempts,
        "gave_up": False,
        "kind": decision.kind,
        "value": decision.value.strip(),
    }


def route_after_repair(state: CompoundState) -> str:
    return "fail" if state.get("gave_up") else "resolve"


async def screen_node(state: CompoundState, config: RunnableConfig) -> dict[str, Any]:
    ctx = ctx_of(config)
    ref, sm, resolved = state["ref"], state["sm"], state.get("resolved")

    def _run() -> tuple[dict, str]:
        results = {name: registry.get(name).run(sm.mol) for name in state["checks"]}
        return results, mol_to_svg(sm.mol)

    t0 = time.perf_counter()
    async with ctx.meter.span("screen"):
        results, svg = await asyncio.to_thread(_run)
    elapsed = (time.perf_counter() - t0) * 1000
    for name, r in results.items():
        if r.passed is None:
            verdict = f"score {r.score:.2f}" if r.score is not None else "computed"
        else:
            verdict = "pass" if r.passed else "fail"
        ctx.trace.add(
            "screen",
            "code",
            f"{name.capitalize() if name != 'qed' else 'QED'}: {verdict}",
            detail=" · ".join(r.explanations) or (f"score {r.score:.2f}" if r.score is not None else ""),
            compound=ref.mention,
            ms=elapsed / max(len(results), 1),
            data={
                "violations": r.violation_count,
                "score": r.score,
                **{m.name: m.value for m in r.metrics},
            },
        )

    via = state["via"]
    if state["attempts"] > 0 and via in ("name", "normalized", "autocomplete"):
        via = "repaired"
    note = None
    if resolved and resolved.candidates > 1:
        note = f"PubChem returned {resolved.candidates} matches; used CID {resolved.cid}."
    recovered = [e.model_copy(update={"recovered": True}) for e in state["errors"]]
    outcome = CompoundOutcome(
        mention=ref.mention,
        status="ok",
        name=_display_name(resolved.query if resolved else ref.mention),
        cid=resolved.cid if resolved else None,
        inchikey=resolved.inchikey if resolved else None,
        resolved_via=via,
        repair_attempts=state["attempts"],
        ambiguity_note=note,
        standardization=sm.info,
        checks=results,
        svg=svg,
        errors=recovered,
    )
    return {"outcome": outcome}


async def fail_node(state: CompoundState, config: RunnableConfig) -> dict[str, Any]:
    ctx_of(config).trace.add(
        "fail",
        "code",
        "Could not screen this compound",
        status="error",
        detail=state["errors"][-1].message if state["errors"] else "Unknown failure.",
        compound=state["ref"].mention,
        data={"repair_attempts": state["attempts"]},
    )
    outcome = CompoundOutcome(
        mention=state["ref"].mention,
        status="failed",
        repair_attempts=state["attempts"],
        errors=state["errors"],
    )
    return {"outcome": outcome}


def build_compound_graph():
    g = StateGraph(CompoundState)
    g.add_node("resolve", resolve_node)
    g.add_node("repair", repair_node)
    g.add_node("screen", screen_node)
    g.add_node("fail", fail_node)
    g.add_edge(START, "resolve")
    g.add_conditional_edges(
        "resolve", route_after_resolve, {"screen": "screen", "repair": "repair", "fail": "fail"}
    )
    g.add_conditional_edges("repair", route_after_repair, {"resolve": "resolve", "fail": "fail"})
    g.add_edge("screen", END)
    g.add_edge("fail", END)
    return g.compile()


_COMPOUND_GRAPH = build_compound_graph()


async def compound_node(payload: dict, config: RunnableConfig) -> dict:
    """Parent-graph node, fanned out with Send: runs the compound subgraph for one compound."""
    ref: CompoundRef = payload["ref"]
    final = await _COMPOUND_GRAPH.ainvoke(
        {
            "index": payload["index"],
            "ref": ref,
            "checks": payload["checks"],
            "kind": ref.kind,
            "value": ref.value,
            "attempts": 0,
            "tried": [],
            "errors": [],
            "error": None,
            "gave_up": False,
        },
        config=config,
    )
    outcome: CompoundOutcome = final["outcome"]
    return {"outcomes": [(payload["index"], outcome)]}
