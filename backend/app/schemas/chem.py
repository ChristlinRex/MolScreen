"""Result models shared by the chemistry tools, the agent and the API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Metric(BaseModel):
    """One computed property, optionally compared against a rule threshold."""

    name: str
    value: float
    threshold: float | None = None
    operator: Literal["<=", ">="] | None = None
    violated: bool = False


class CheckResult(BaseModel):
    """Outcome of one screening check on one molecule."""

    check: str
    # None means the check has no pass/fail semantics (e.g. QED is a score).
    passed: bool | None = None
    score: float | None = None
    violation_count: int = 0
    metrics: list[Metric] = Field(default_factory=list)
    # Human-readable statements generated from templates in code, never by an LLM.
    explanations: list[str] = Field(default_factory=list)


class StandardizationInfo(BaseModel):
    input_smiles: str
    parent_smiles: str
    notes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
