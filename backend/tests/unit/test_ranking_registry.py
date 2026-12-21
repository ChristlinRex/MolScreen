import pytest

from app.schemas.chem import CheckResult, Metric
from app.tools import registry
from app.tools.chem.ranking import rank_candidates


def res(check, violations=0, score=None, mw=None):
    metrics = [Metric(name="MW", value=mw)] if mw is not None else []
    return CheckResult(check=check, violation_count=violations, score=score, metrics=metrics)


def test_fewer_violations_wins_over_qed():
    ranked = rank_candidates(
        {
            "A": {"lipinski": res("lipinski", 2, mw=550), "qed": res("qed", score=0.9, mw=550)},
            "B": {"lipinski": res("lipinski", 0, mw=300), "qed": res("qed", score=0.4, mw=300)},
        }
    )
    assert [r.name for r in ranked] == ["B", "A"]


def test_qed_breaks_violation_ties_then_mw():
    ranked = rank_candidates(
        {
            "low": {"qed": res("qed", score=0.3, mw=200)},
            "high": {"qed": res("qed", score=0.8, mw=400)},
            "tie1": {"qed": res("qed", score=0.5, mw=300)},
            "tie2": {"qed": res("qed", score=0.5, mw=250)},
        }
    )
    assert [r.name for r in ranked] == ["high", "tie2", "tie1", "low"]


def test_empty_results_excluded_and_ranks_are_dense():
    ranked = rank_candidates({"ok": {"qed": res("qed", score=0.5)}, "failed": {}})
    assert [(r.rank, r.name) for r in ranked] == [(1, "ok")]


def test_registry_contents_and_dispatch():
    assert set(registry.names()) == {"lipinski", "veber", "qed"}
    assert all(registry.describe().values())
    with pytest.raises(KeyError):
        registry.get("pains")
