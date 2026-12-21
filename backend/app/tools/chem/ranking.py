"""Deterministic candidate ranking. The LLM never ranks; it only narrates this result.

Order: fewer total rule violations first (across the checks that were actually run),
then higher QED, then lower molecular weight as a final tie-breaker.
"""

from __future__ import annotations

from pydantic import BaseModel

from app.schemas.chem import CheckResult


class RankEntry(BaseModel):
    rank: int
    name: str
    total_violations: int
    qed: float | None
    mw: float | None
    basis: str


def _mw(results: dict[str, CheckResult]) -> float | None:
    for check in ("lipinski", "qed"):
        r = results.get(check)
        if r:
            for m in r.metrics:
                if m.name == "MW":
                    return m.value
    return None


def rank_candidates(candidates: dict[str, dict[str, CheckResult]]) -> list[RankEntry]:
    """candidates: display name -> {check name -> CheckResult}. Failed compounds are excluded."""
    rows = []
    for name, results in candidates.items():
        if not results:
            continue
        violations = sum(r.violation_count for r in results.values())
        q = results["qed"].score if "qed" in results else None
        rows.append((name, violations, q, _mw(results)))

    rows.sort(
        key=lambda r: (
            r[1],
            -(r[2] if r[2] is not None else -1.0),
            r[3] if r[3] is not None else float("inf"),
            r[0].lower(),
        )
    )
    return [
        RankEntry(
            rank=i,
            name=n,
            total_violations=v,
            qed=q,
            mw=mw,
            basis="violations, then QED, then MW",
        )
        for i, (n, v, q, mw) in enumerate(rows, start=1)
    ]
