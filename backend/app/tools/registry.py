"""Registry of screening tools.

The registry is the single source of truth for which checks exist. The planner's JSON schema
(the `checks` enum and descriptions) is generated from it, and the plan is validated against
it, so adding a screen means registering one function here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from rdkit import Chem

from app.schemas.chem import CheckResult
from app.tools.chem import rules


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    run: Callable[[Chem.Mol], CheckResult]


_REGISTRY: dict[str, ToolSpec] = {}


def register(spec: ToolSpec) -> None:
    if spec.name in _REGISTRY:
        raise ValueError(f"Tool {spec.name!r} is already registered")
    _REGISTRY[spec.name] = spec


def get(name: str) -> ToolSpec:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"Unknown screening tool: {name!r}") from None


def names() -> list[str]:
    return list(_REGISTRY)


def describe() -> dict[str, str]:
    return {n: s.description for n, s in _REGISTRY.items()}


register(
    ToolSpec(
        "lipinski",
        "Lipinski Rule of Five: oral absorption (MW, logP, H-bond donors/acceptors).",
        rules.lipinski,
    )
)
register(
    ToolSpec(
        "veber",
        "Veber rules: molecular flexibility and polarity (rotatable bonds, TPSA); "
        "predicts oral bioavailability.",
        rules.veber,
    )
)
register(
    ToolSpec(
        "qed",
        "QED: quantitative estimate of overall drug-likeness, a 0-1 score used for ranking.",
        rules.qed,
    )
)
