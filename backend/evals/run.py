"""Run the golden dataset against the real stack (live PubChem + live Claude) and write results.

    python -m evals.run --config baseline --max-usd 0.50
    python -m evals.run --config baseline --config no_fallbacks --config planner_sonnet --max-usd 2

Every run spends real API credits, so a hard --max-usd cap stops the run when reached (remaining
cases are recorded as skipped and the summary is flagged `truncated`). Results go to
evals/results/<config>.jsonl and evals/results/summary.json (committed so the deployed audit page
works even when the host disk is ephemeral).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from app.agent.llm import AnthropicLLM
from app.agent.service import ScreeningService
from app.config import Settings
from app.telemetry.budget import DailyBudget
from app.telemetry.cost import PRICES_AS_OF
from app.tools.pubchem import PubChemClient
from evals.scoring import (
    EvalCase,
    aggregate,
    case_detail,
    check_pr,
    load_cases,
    load_category_info,
    score_case,
)

RESULTS = Path(__file__).with_name("results")

# Ablations. Each is a settings override relative to the baseline configuration.
CONFIGS: dict[str, dict] = {
    "baseline": {},
    "planner_sonnet": {"planner_model": "claude-sonnet-5-5"},
    "no_fallbacks": {"deterministic_fallbacks": False},
    "no_repair": {"max_repair_attempts": 0},
    "no_numcheck": {"check_numbers_in_prose": False},
}


async def run_case(svc: ScreeningService, case: EvalCase, config: str) -> dict:
    t0 = time.perf_counter()
    resp = await svc.run(case.query)
    wall_ms = (time.perf_counter() - t0) * 1000
    assertions = score_case(case, resp)
    tp, planned, expected = check_pr(case, resp)
    t = resp.telemetry
    return {
        "id": case.id,
        "category": case.category,
        "config": config,
        "passed": all(assertions.values()),
        "assertions": assertions,
        "status": resp.status,
        "usd": t.usd,
        "llm_calls": t.llm_calls,
        "input_tokens": t.input_tokens,
        "output_tokens": t.output_tokens,
        "latency_ms": round(wall_ms, 1),
        "pubchem_calls": t.pubchem_calls,
        "check_tp": tp,
        "check_planned": planned,
        "check_expected": expected,
        "repair_attempts": sum(c.repair_attempts for c in resp.compounds),
        "unrecovered_errors": [e.error_class for e in resp.errors if not e.recovered],
        "recovered_errors": [e.error_class for e in resp.errors if e.recovered],
        "per_node": [s.model_dump() for s in t.per_node],
        "plan_checks": resp.plan.checks if resp.plan else [],
    }


async def main_async(args: argparse.Namespace) -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. This harness calls the live API and spends credits.")
        return 2
    unknown = [c for c in args.config if c not in CONFIGS]
    if unknown:
        print(f"Unknown config(s): {unknown}. Available: {list(CONFIGS)}")
        return 2

    cases = load_cases()
    if args.category:
        cases = [c for c in cases if c.category in args.category]
    if args.limit:
        cases = cases[: args.limit]
    by_id = {c.id: c for c in cases}
    RESULTS.mkdir(exist_ok=True)

    spent = 0.0
    truncated = False
    summary: dict = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "prices_as_of": PRICES_AS_OF,
        "dataset_size": len(cases),
        "max_usd": args.max_usd,
        "category_info": load_category_info(),
        "configs": {},
    }

    async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=5.0)) as http:
        for name in args.config:
            settings = Settings(_env_file=None, **CONFIGS[name])
            pubchem = PubChemClient(http)
            svc = ScreeningService(
                settings,
                AnthropicLLM(os.environ["ANTHROPIC_API_KEY"], settings.llm_timeout_s),
                pubchem,
                DailyBudget(1e9),
            )
            rows: list[dict] = []
            sem = asyncio.Semaphore(args.concurrency)

            async def one(case: EvalCase, svc=svc, name=name, sem=sem, rows=rows) -> None:
                nonlocal spent, truncated
                async with sem:
                    if spent >= args.max_usd:
                        truncated = True
                        return
                    row = await run_case(svc, case, name)
                    spent += row["usd"]
                    rows.append(row)
                    mark = "PASS" if row["passed"] else "FAIL"
                    print(f"[{name}] {mark} {case.id:40} ${row['usd']:.5f}  (total ${spent:.4f})")

            await asyncio.gather(*(one(c) for c in cases))
            rows.sort(key=lambda r: r["id"])
            with (RESULTS / f"{name}.jsonl").open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            summary["configs"][name] = {
                "overrides": CONFIGS[name],
                "models": {"planner": settings.planner_model, "synthesis": settings.synthesis_model},
                **aggregate(rows),
                "cases": [case_detail(r, by_id[r["id"]]) for r in rows],
            }

    summary["truncated"] = truncated
    summary["total_usd"] = round(spent, 6)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nTotal spend ${spent:.4f}{' (TRUNCATED by --max-usd)' if truncated else ''}")
    for name, s in summary["configs"].items():
        print(
            f"{name:16} pass {s['pass_rate']:.0%}  ${s['usd_per_100_queries']}/100q  "
            f"calls {s['avg_llm_calls']}  p50 {s['p50_latency_ms']}ms"
        )
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", action="append", default=None, help=f"one of {list(CONFIGS)}")
    p.add_argument("--max-usd", type=float, default=1.0, help="hard spend cap for the whole run")
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--limit", type=int, default=0, help="only the first N cases")
    p.add_argument("--category", action="append", default=None)
    args = p.parse_args()
    args.config = args.config or ["baseline"]
    sys.exit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
