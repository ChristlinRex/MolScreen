"""The planner's structured output. Validated by Pydantic and against the tool registry."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.tools import registry

RefusalReason = Literal["none", "off_topic", "injection_attempt", "unsupported_request"]


class CompoundRef(BaseModel):
    mention: str = Field(description="The compound exactly as the user wrote it.")
    kind: Literal["name", "smiles"] = Field(
        description="'smiles' only if the user supplied a SMILES string; otherwise 'name'."
    )
    value: str = Field(
        description="For 'name': the best generic/INN or common chemical name to search PubChem "
        "(map brand names to generic names, fix obvious typos). For 'smiles': the SMILES verbatim."
    )


class ScreeningPlan(BaseModel):
    in_scope: bool
    refusal_reason: RefusalReason = "none"
    message: str = Field(default="", description="One short sentence shown to the user if out of scope.")
    compounds: list[CompoundRef] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    checks_rationale: str = ""
    rank: bool = False


def plan_json_schema() -> dict:
    """JSON schema for structured output, generated from the registry so new tools appear
    automatically. Only keywords supported by structured outputs are used."""
    return {
        "type": "object",
        "properties": {
            "in_scope": {"type": "boolean"},
            "refusal_reason": {
                "type": "string",
                "enum": ["none", "off_topic", "injection_attempt", "unsupported_request"],
            },
            "message": {"type": "string"},
            "compounds": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "mention": {"type": "string"},
                        "kind": {"type": "string", "enum": ["name", "smiles"]},
                        "value": {"type": "string"},
                    },
                    "required": ["mention", "kind", "value"],
                    "additionalProperties": False,
                },
            },
            "checks": {"type": "array", "items": {"type": "string", "enum": registry.names()}},
            "checks_rationale": {"type": "string"},
            "rank": {"type": "boolean"},
        },
        "required": [
            "in_scope",
            "refusal_reason",
            "message",
            "compounds",
            "checks",
            "checks_rationale",
            "rank",
        ],
        "additionalProperties": False,
    }


class RepairDecision(BaseModel):
    action: Literal["retry", "give_up"]
    kind: Literal["name", "smiles"] = "name"
    value: str = ""
    note: str = ""


def repair_json_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["retry", "give_up"]},
            "kind": {"type": "string", "enum": ["name", "smiles"]},
            "value": {"type": "string"},
            "note": {"type": "string"},
        },
        "required": ["action", "kind", "value", "note"],
        "additionalProperties": False,
    }


class SynthesisDraft(BaseModel):
    summary: str
    tradeoffs: list[str] = Field(default_factory=list)
    recommendation: str = ""


def synthesis_json_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "tradeoffs": {"type": "array", "items": {"type": "string"}},
            "recommendation": {"type": "string"},
        },
        "required": ["summary", "tradeoffs", "recommendation"],
        "additionalProperties": False,
    }
