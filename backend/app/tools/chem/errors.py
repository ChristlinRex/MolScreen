from __future__ import annotations

from enum import StrEnum


class ErrorClass(StrEnum):
    """Failure taxonomy shared by tools, the agent graph and the eval harness."""

    NOT_FOUND = "not_found"
    AMBIGUOUS = "ambiguous"
    INVALID_SMILES = "invalid_smiles"
    SCHEMA_ERROR = "schema_error"
    UPSTREAM_UNAVAILABLE = "upstream_unavailable"
    UNSUPPORTED_STRUCTURE = "unsupported_structure"
    PLAN_WRONG_CHECKS = "plan_wrong_checks"
    BUDGET_EXCEEDED = "budget_exceeded"
    INJECTION_BLOCKED = "injection_blocked"
    OFF_TOPIC = "off_topic"
    LLM_UNAVAILABLE = "llm_unavailable"
    SYNTHESIS_MISMATCH = "synthesis_mismatch"


class ChemError(Exception):
    def __init__(self, error_class: ErrorClass, message: str):
        super().__init__(message)
        self.error_class = error_class
        self.message = message
