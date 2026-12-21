"""Parent LangGraph: planner -> fan-out per compound -> rank -> synthesize."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.agent.nodes.compound import compound_node
from app.agent.nodes.finalize import rank_node, synthesize_node
from app.agent.nodes.planner import planner_node
from app.schemas.api import ErrorInfo, Synthesis
from app.schemas.plan import ScreeningPlan
from app.tools.chem.ranking import RankEntry


class ScreenState(TypedDict, total=False):
    query: str
    plan: ScreeningPlan | None
    warnings: list[str]
    fatal: ErrorInfo | None
    outcomes: Annotated[list, operator.add]  # (index, CompoundOutcome) pairs from parallel branches
    ranking: list[RankEntry]
    synthesis: Synthesis | None
    synth_errors: list[ErrorInfo]


def route_after_plan(state: ScreenState):
    if state.get("fatal"):
        return END
    plan = state["plan"]
    return [
        Send("compound", {"index": i, "ref": ref, "checks": plan.checks})
        for i, ref in enumerate(plan.compounds)
    ]


def build_graph():
    g = StateGraph(ScreenState)
    g.add_node("planner", planner_node)
    g.add_node("compound", compound_node)
    g.add_node("rank", rank_node)
    g.add_node("synthesize", synthesize_node)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", route_after_plan, ["compound", END])
    g.add_edge("compound", "rank")
    g.add_edge("rank", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()
