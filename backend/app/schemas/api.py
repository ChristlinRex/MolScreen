"""Public request/response models for the API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.chem import CheckResult, StandardizationInfo
from app.schemas.plan import ScreeningPlan
from app.tools.chem.ranking import RankEntry


class ScreenRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)


class ErrorInfo(BaseModel):
    compound: str | None = None
    stage: str
    error_class: str
    message: str
    recovered: bool = False


class CompoundOutcome(BaseModel):
    mention: str
    status: Literal["ok", "failed"]
    name: str | None = None
    cid: int | None = None
    inchikey: str | None = None
    resolved_via: str | None = None  # name | normalized | autocomplete | input_smiles | repaired
    repair_attempts: int = 0
    ambiguity_note: str | None = None
    standardization: StandardizationInfo | None = None
    checks: dict[str, CheckResult] = Field(default_factory=dict)
    svg: str | None = None
    errors: list[ErrorInfo] = Field(default_factory=list)


class Synthesis(BaseModel):
    summary: str
    tradeoffs: list[str] = Field(default_factory=list)
    recommendation: str = ""
    caveats: list[str] = Field(default_factory=list)
    source: Literal["llm", "template"] = "llm"


class NodeSpan(BaseModel):
    node: str
    calls: int = 0
    latency_ms: float = 0.0  # summed across parallel branches
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0


class Telemetry(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    usd: float = 0.0
    latency_ms: float = 0.0
    pubchem_calls: int = 0
    models: list[str] = Field(default_factory=list)
    per_node: list[NodeSpan] = Field(default_factory=list)


class LLMTrace(BaseModel):
    """What one model call received and returned (shown to the user in the trace panel)."""

    model: str
    effort: str
    max_tokens: int
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    usd: float = 0.0
    stop_reason: str | None = None
    system: str = ""
    user: str = ""
    response: str = ""


class TraceEvent(BaseModel):
    """One step of the run, in the order it happened."""

    seq: int
    t_ms: float  # offset from the start of the request
    node: str  # intake | planner | resolve | repair | screen | fail | rank | synthesize
    lane: Literal["guardrail", "llm", "tool", "code"]
    status: Literal["ok", "info", "warn", "error"] = "ok"
    title: str
    detail: str = ""
    compound: str | None = None
    ms: float | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    llm: LLMTrace | None = None


class ScreenResponse(BaseModel):
    request_id: str
    status: Literal["ok", "partial", "failed"]
    message: str | None = None
    plan: ScreeningPlan | None = None
    compounds: list[CompoundOutcome] = Field(default_factory=list)
    ranking: list[RankEntry] = Field(default_factory=list)
    synthesis: Synthesis | None = None
    errors: list[ErrorInfo] = Field(default_factory=list)
    telemetry: Telemetry = Field(default_factory=Telemetry)
    trace: list[TraceEvent] = Field(default_factory=list)
