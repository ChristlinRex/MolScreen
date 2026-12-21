"""Deterministic screening checks: Lipinski Rule of Five, Veber rules and QED.

All numbers come from RDKit descriptors. Explanations are templated here so no LLM ever
has to transcribe a value.

Definitions used (documented in the README):
- Lipinski: MW <= 500, Crippen MolLogP <= 5, HBD <= 5, HBA <= 10 (RDKit Lipinski counters).
  A compound passes with at most one violation (Lipinski 1997). `strict_pass` flags zero.
- Veber: TPSA <= 140 and rotatable bonds <= 10 (Veber 2002).
- QED: Bickerton 2012 desirability score in [0, 1], using RDKit's default weights. It has no
  pass/fail semantics; we report the conventional band (>=0.67 attractive, 0.34-0.67 moderate).
"""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import QED, Crippen, Descriptors, Lipinski, rdMolDescriptors

from app.schemas.chem import CheckResult, Metric

LIPINSKI_MAX_VIOLATIONS_TO_PASS = 1


def _metric(name: str, value: float, threshold: float, op: str) -> Metric:
    violated = value > threshold if op == "<=" else value < threshold
    return Metric(
        name=name,
        value=round(float(value), 3),
        threshold=threshold,
        operator=op,  # type: ignore[arg-type]
        violated=violated,
    )


def _explain(m: Metric) -> str:
    # Templated, e.g. "MW 558.6 > 500" for a violated "<=" rule.
    flipped = ">" if m.operator == "<=" else "<"
    return f"{m.name} {m.value:g} {flipped} {m.threshold:g}"


def lipinski(mol: Chem.Mol) -> CheckResult:
    metrics = [
        _metric("MW", Descriptors.MolWt(mol), 500, "<="),
        _metric("logP", Crippen.MolLogP(mol), 5, "<="),
        _metric("HBD", Lipinski.NumHDonors(mol), 5, "<="),
        _metric("HBA", Lipinski.NumHAcceptors(mol), 10, "<="),
    ]
    violated = [m for m in metrics if m.violated]
    return CheckResult(
        check="lipinski",
        passed=len(violated) <= LIPINSKI_MAX_VIOLATIONS_TO_PASS,
        violation_count=len(violated),
        metrics=metrics,
        explanations=[_explain(m) for m in violated] or ["No Rule-of-5 violations."],
    )


def veber(mol: Chem.Mol) -> CheckResult:
    metrics = [
        _metric("TPSA", rdMolDescriptors.CalcTPSA(mol), 140, "<="),
        _metric("RotB", rdMolDescriptors.CalcNumRotatableBonds(mol), 10, "<="),
    ]
    violated = [m for m in metrics if m.violated]
    return CheckResult(
        check="veber",
        passed=not violated,
        violation_count=len(violated),
        metrics=metrics,
        explanations=[_explain(m) for m in violated] or ["Meets both Veber criteria."],
    )


def qed(mol: Chem.Mol) -> CheckResult:
    score = float(QED.qed(mol))
    props = QED.properties(mol)
    metrics = [
        Metric(name="MW", value=round(props.MW, 3)),
        Metric(name="ALogP", value=round(props.ALOGP, 3)),
        Metric(name="HBA", value=float(props.HBA)),
        Metric(name="HBD", value=float(props.HBD)),
        Metric(name="PSA", value=round(props.PSA, 3)),
        Metric(name="RotB", value=float(props.ROTB)),
        Metric(name="Aromatic rings", value=float(props.AROM)),
        Metric(name="Structural alerts", value=float(props.ALERTS)),
    ]
    band = "attractive" if score >= 0.67 else "moderate" if score >= 0.34 else "unattractive"
    return CheckResult(
        check="qed",
        passed=None,
        score=round(score, 4),
        metrics=metrics,
        explanations=[f"QED {score:.2f} ({band} drug-likeness band)."],
    )
