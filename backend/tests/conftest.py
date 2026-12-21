from __future__ import annotations

import json

import httpx
import pytest

from app.agent.llm import LLMResponse
from app.agent.service import ScreeningService
from app.config import Settings
from app.telemetry.budget import DailyBudget
from app.telemetry.cost import Usage
from app.tools.pubchem import PubChemClient

NAME_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{}/property/SMILES,InChIKey,Title/JSON"
AUTO_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/autocomplete/compound/{}/json"
NOT_FOUND = {"Fault": {"Code": "PUGREST.NotFound", "Message": "No CID found"}}

IBUPROFEN = "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"
ATORVASTATIN_CA = (
    "CC(C)C1=C(C(=C(N1CCC(CC(CC(=O)[O-])O)O)C2=CC=C(C=C2)F)C3=CC=CC=C3)C(=O)NC4=CC=CC=C4."
    "CC(C)C1=C(C(=C(N1CCC(CC(CC(=O)[O-])O)O)C2=CC=C(C=C2)F)C3=CC=CC=C3)C(=O)NC4=CC=CC=C4.[Ca+2]"
)


def pubchem_body(cid: int, smiles: str, title: str) -> dict:
    return {
        "PropertyTable": {
            "Properties": [{"CID": cid, "SMILES": smiles, "InChIKey": f"KEY{cid}", "Title": title}]
        }
    }


def plan_json(compounds, checks=("lipinski", "veber", "qed"), rank=True, **over) -> str:
    base = {
        "in_scope": True,
        "refusal_reason": "none",
        "message": "",
        "compounds": [{"mention": m, "kind": k, "value": v} for (m, k, v) in compounds],
        "checks": list(checks),
        "checks_rationale": "test",
        "rank": rank,
    }
    base.update(over)
    return json.dumps(base)


def synth_json(summary="Both compounds were screened.", tradeoffs=(), recommendation="") -> str:
    return json.dumps({"summary": summary, "tradeoffs": list(tradeoffs), "recommendation": recommendation})


def repair_json(action="retry", value="", kind="name") -> str:
    return json.dumps({"action": action, "kind": kind, "value": value, "note": "test"})


class ScriptedLLM:
    """Fake LLM. Dispatches on the requested schema and pops queued responses per role."""

    def __init__(self, planner=(), repair=(), synthesis=()):
        self.queues = {
            "planner": list(planner),
            "repair": list(repair),
            "synthesis": list(synthesis),
        }
        self.calls: list[dict] = []

    async def complete(self, *, model, system, user, max_tokens, schema, effort) -> LLMResponse:
        props = schema["properties"]
        role = "planner" if "in_scope" in props else "repair" if "action" in props else "synthesis"
        self.calls.append({"role": role, "model": model, "user": user, "effort": effort})
        queue = self.queues[role]
        text = queue.pop(0) if len(queue) > 1 else queue[0]
        return LLMResponse(text=text, usage=Usage(input_tokens=1000, output_tokens=200), model=model)


def make_settings(**over) -> Settings:
    return Settings(_env_file=None, **over)


@pytest.fixture
async def http():
    async with httpx.AsyncClient() as client:
        yield client


@pytest.fixture
def build(http):
    def _build(llm: ScriptedLLM, budget_usd: float = 100.0, **settings_over) -> ScreeningService:
        pc = PubChemClient(http, min_interval_s=0, backoff_s=0)
        return ScreeningService(make_settings(**settings_over), llm, pc, DailyBudget(budget_usd))

    return _build
