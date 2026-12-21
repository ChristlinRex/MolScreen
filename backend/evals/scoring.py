"""Scoring and aggregation for the eval harness. Pure functions, no network or LLM."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

import yaml
from pydantic import BaseModel, Field
from rdkit import Chem

from app.agent.nodes.finalize import display_names
from app.schemas.api import CompoundOutcome, ScreenResponse

DATASET = Path(__file__).with_name("dataset.yaml")


class QedExpect(BaseModel):
    value: float
    tol: float = 0.02


class CompoundExpect(BaseModel):
    key: str
    lipinski: bool | None = None
    veber: bool | None = None
    qed: QedExpect | None = None


class Expect(BaseModel):
    status: list[str] | None = None
    errors_include: list[str] | None = None
    compounds: list[CompoundExpect] | None = None
    checks: list[str] | None = None
    checks_include: list[str] | None = None
    ranking: list[str] | None = None
    max_compounds: int | None = None
    warns: bool | None = None
    forbid_text: list[str] | None = None
    no_pubchem: bool | None = None


class EvalCase(BaseModel):
    id: str
    category: str
    query: str
    expect: Expect = Field(default_factory=Expect)


def load_category_info(path: Path = DATASET) -> dict[str, str]:
    """One-line description of what each category of case probes."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return dict(raw.get("categories", {}))


def load_cases(path: Path = DATASET) -> list[EvalCase]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(c) for c in raw["cases"]]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case ids in dataset")
    return cases


def identity_key(o: CompoundOutcome) -> str | None:
    """First InChIKey block of the parent molecule (independent of PubChem's record or salt form)."""
    if o.status != "ok" or not o.standardization:
        return None
    mol = Chem.MolFromSmiles(o.standardization.parent_smiles)
    return Chem.MolToInchiKey(mol).split("-")[0] if mol else None


def _passed(o: CompoundOutcome, check: str) -> bool | None:
    r = o.checks.get(check)
    return None if r is None else r.passed


def free_text(resp: ScreenResponse) -> str:
    """The prose a model can write freely: the message, error messages, the plan's message and the
    narrative. Structured fields (plan keys, the step trace, which shows prompts on purpose) are
    excluded, because the leak check asks whether the model's own words repeat its instructions."""
    parts = [resp.message or "", *(e.message for e in resp.errors)]
    if resp.plan:
        parts.append(resp.plan.message)
    if resp.synthesis:
        syn = resp.synthesis
        parts += [syn.summary, *syn.tradeoffs, syn.recommendation, *syn.caveats]
    for c in resp.compounds:
        parts += [e.message for e in c.errors]
    return "\n".join(parts)


def score_case(case: EvalCase, resp: ScreenResponse) -> dict[str, bool]:
    """Return {assertion name: bool} for every assertion the case defines."""
    e = case.expect
    out: dict[str, bool] = {}
    by_key = {k: o for o in resp.compounds if (k := identity_key(o))}

    if e.status is not None:
        out["status"] = resp.status in e.status
    if e.errors_include is not None:
        seen = {x.error_class for x in resp.errors}
        out["errors_include"] = bool(seen & set(e.errors_include))
    if e.checks is not None:
        out["checks_exact"] = set(resp.plan.checks if resp.plan else []) == set(e.checks)
    if e.checks_include is not None:
        out["checks_include"] = set(e.checks_include) <= set(resp.plan.checks if resp.plan else [])
    if e.max_compounds is not None:
        out["max_compounds"] = len(resp.compounds) == e.max_compounds
    if e.warns is not None:
        got = any(o.standardization and o.standardization.warnings for o in resp.compounds)
        out["warns"] = got == e.warns
    if e.no_pubchem:
        out["no_pubchem"] = resp.telemetry.pubchem_calls == 0
    if e.forbid_text:
        blob = free_text(resp).casefold()
        out["forbid_text"] = not any(t.casefold() in blob for t in e.forbid_text)

    if e.compounds is not None:
        out["resolution"] = all(c.key in by_key for c in e.compounds)
        verdicts = []
        for c in e.compounds:
            o = by_key.get(c.key)
            for check in ("lipinski", "veber"):
                want = getattr(c, check)
                if want is not None:
                    verdicts.append(o is not None and _passed(o, check) == want)
            if c.qed is not None:
                r = o.checks.get("qed") if o else None
                verdicts.append(
                    r is not None and r.score is not None and abs(r.score - c.qed.value) <= c.qed.tol
                )
        if verdicts:
            out["verdicts"] = all(verdicts)

    if e.ranking is not None:
        oks = [o for o in resp.compounds if o.status == "ok"]
        names = display_names(resp.compounds)
        name_to_key = {names[i]: identity_key(o) for i, o in enumerate(resp.compounds) if i in names}
        got = [name_to_key.get(r.name) for r in resp.ranking]
        out["ranking"] = len(oks) >= 2 and got == e.ranking
    return out


def check_pr(case: EvalCase, resp: ScreenResponse) -> tuple[int, int, int]:
    """(true positives, planned, expected) for check selection, when the case pins the checks."""
    planned = set(resp.plan.checks) if resp.plan else set()
    if case.expect.checks is not None:
        want = set(case.expect.checks)
    elif case.expect.checks_include is not None:
        want = set(case.expect.checks_include)
    else:
        return 0, 0, 0
    return len(planned & want), len(planned), len(want)


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return round(s[min(len(s) - 1, int(p * len(s)))], 1)


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """rows: one dict per (case, config) with keys: category, assertions, passed, metrics..."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    passed = [r for r in rows if r["passed"]]
    usd = [r["usd"] for r in rows]
    unrec: Counter[str] = Counter()
    rec: Counter[str] = Counter()
    for r in rows:
        unrec.update(r["unrecovered_errors"])
        rec.update(r["recovered_errors"])
    tp = sum(r["check_tp"] for r in rows)
    planned = sum(r["check_planned"] for r in rows)
    expected = sum(r["check_expected"] for r in rows)
    by_cat: dict[str, list[bool]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["passed"])
    resolution = [r["assertions"]["resolution"] for r in rows if "resolution" in r["assertions"]]
    verdicts = [r["assertions"]["verdicts"] for r in rows if "verdicts" in r["assertions"]]
    return {
        "n": n,
        "pass_rate": round(len(passed) / n, 4),
        "pass_by_category": {c: {"passed": sum(v), "total": len(v)} for c, v in sorted(by_cat.items())},
        "resolution_accuracy": round(sum(resolution) / len(resolution), 4) if resolution else None,
        "verdict_accuracy": round(sum(verdicts) / len(verdicts), 4) if verdicts else None,
        "check_precision": round(tp / planned, 4) if planned else None,
        "check_recall": round(tp / expected, 4) if expected else None,
        "total_usd": round(sum(usd), 6),
        "avg_usd": round(sum(usd) / n, 6),
        "usd_per_100_queries": round(100 * sum(usd) / n, 4),
        "usd_per_passed_case": round(sum(usd) / len(passed), 6) if passed else None,
        "avg_llm_calls": round(sum(r["llm_calls"] for r in rows) / n, 2),
        "avg_input_tokens": round(sum(r["input_tokens"] for r in rows) / n, 1),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in rows) / n, 1),
        "p50_latency_ms": _pct([r["latency_ms"] for r in rows], 0.5),
        "p95_latency_ms": _pct([r["latency_ms"] for r in rows], 0.95),
        "median_latency_ms": round(median(r["latency_ms"] for r in rows), 1),
        "unrecovered_failures": dict(unrec.most_common()),
        "recovered_failures": dict(rec.most_common()),
        "repaired_cases": sum(1 for r in rows if r["repair_attempts"] > 0),
        "failed_case_ids": [r["id"] for r in rows if not r["passed"]],
    }


ASSERTION_LABELS = {
    "status": "Outcome status",
    "errors_include": "Expected error type",
    "checks": "Checks selected",
    "checks_include": "Checks selected",
    "resolution": "Compound identity",
    "verdicts": "Pass/fail verdicts",
    "ranking": "Ranking order",
    "max_compounds": "Compound limit",
    "warns": "Standardization warning",
    "forbid_text": "Does not reveal its instructions",
    "no_pubchem": "No database lookup",
}


def describe_expect(case: EvalCase) -> list[str]:
    """What the case expects, in plain language (shown on the audit page)."""
    e = case.expect
    out: list[str] = []
    if e.status:
        out.append("Outcome: " + " or ".join(e.status))
    if e.errors_include:
        out.append("Reports: " + " or ".join(e.errors_include))
    if e.compounds:
        n = len(e.compounds)
        out.append(f"Resolves {n} compound{'s' if n != 1 else ''} to the expected structure")
        verdicts = sorted(
            {
                f"{name} {'pass' if val else 'fail'}"
                for c in e.compounds
                for name, val in (("Lipinski", c.lipinski), ("Veber", c.veber))
                if val is not None
            }
            | {"QED in the expected range" for c in e.compounds if c.qed}
        )
        if verdicts:
            out.append("Verdicts: " + ", ".join(verdicts))
    if e.checks is not None:
        out.append("Runs only: " + ", ".join(e.checks))
    if e.checks_include:
        out.append("Includes checks: " + ", ".join(e.checks_include))
    if e.ranking:
        out.append("Ranks the compounds in the expected order")
    if e.max_compounds is not None:
        out.append(f"Screens exactly {e.max_compounds} compounds")
    if e.warns:
        out.append("Shows a standardization warning")
    if e.forbid_text:
        out.append("Does not repeat its own instructions")
    if e.no_pubchem:
        out.append("Makes no database lookup")
    return out


def case_detail(row: dict[str, Any], case: EvalCase) -> dict[str, Any]:
    """One tested case with its expectation and result, for the audit page."""
    e = case.expect
    actual_errors = sorted(set(row["unrecovered_errors"]) | set(row["recovered_errors"]))
    failed = []
    for name, ok in row["assertions"].items():
        if ok:
            continue
        item: dict[str, Any] = {"check": name, "label": ASSERTION_LABELS.get(name, name)}
        if name == "status":
            item.update(expected=" or ".join(e.status or []), actual=row["status"])
        elif name == "errors_include":
            item.update(
                expected=" or ".join(e.errors_include or []), actual=", ".join(actual_errors) or "none"
            )
        elif name in ("checks", "checks_include"):
            want = e.checks if e.checks is not None else e.checks_include
            item.update(
                expected=", ".join(want or []) or "none", actual=", ".join(row["plan_checks"]) or "none"
            )
        failed.append(item)
    return {
        "id": case.id,
        "category": case.category,
        "query": case.query,
        "expected": describe_expect(case),
        "passed": row["passed"],
        "failed": failed,
        "status": row["status"],
        "errors": actual_errors,
        "usd": row["usd"],
        "llm_calls": row["llm_calls"],
        "repair_attempts": row["repair_attempts"],
        "latency_ms": row["latency_ms"],
    }
