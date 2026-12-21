"""Rebuild evals/results/summary.json from the saved <config>.jsonl files. No API calls, no spend.

    python -m evals.rebuild

Use it after changing how results are summarised (for example the per-case detail shown on the audit
page). It keeps the run metadata (date, spend, truncation) and re-derives everything else.
"""

from __future__ import annotations

import json

from evals.run import RESULTS
from evals.scoring import aggregate, case_detail, load_cases, load_category_info


def main() -> int:
    path = RESULTS / "summary.json"
    if not path.exists():
        print("No summary.json to rebuild; run python -m evals.run first.")
        return 1
    summary = json.loads(path.read_text(encoding="utf-8"))
    by_id = {c.id: c for c in load_cases()}
    for name, cfg in summary["configs"].items():
        file = RESULTS / f"{name}.jsonl"
        if not file.exists():
            print(f"skipping {name}: {file.name} is missing")
            continue
        rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line]
        rows = [r for r in rows if r["id"] in by_id]
        cfg.update(aggregate(rows))
        cfg["cases"] = [case_detail(r, by_id[r["id"]]) for r in rows]
    summary["category_info"] = load_category_info()
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Rebuilt {path.name} for {len(summary['configs'])} configuration(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
