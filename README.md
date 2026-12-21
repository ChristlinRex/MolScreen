# MolScreen

A password-protected web app that pre-screens drug candidates from a plain-English request.

> "Compare Lipitor and Ibuprofen for oral bioavailability and rank their drug-likeness"

An LLM plans the request, PubChem resolves the compounds, RDKit computes **Lipinski's Rule of Five**, **Veber's rules** and **QED** deterministically, failures are diagnosed and retried within a cap, and the API returns verdicts, a deterministic ranking, a short trade-off narrative, and exact token / USD / latency telemetry.

```
React (Vite, TS)  ──X-API-Key──▶  FastAPI + SlowAPI
                                      │
                                      ▼  LangGraph
        planner (LLM) ─▶ fan-out per compound ─▶ rank (code) ─▶ synthesize (LLM)
                            │
              resolve (PubChem) ─▶ standardize (RDKit) ─▶ screen (RDKit)
                  │ NOT_FOUND / AMBIGUOUS
                  ▼
              repair (LLM, ≤3 per compound)  ──▶ back to resolve
```

## Design decisions

| Decision | Why |
|---|---|
| **LLM plans and explains; code computes and ranks.** | No number or ranking ever comes from the model. Violation explanations are templated (`MW 558.65 > 500`). |
| **Number-consistency check on the narrative.** | Every number in the model's prose must match a computed value (to its rounding), else one corrective retry, then a deterministic template summary. |
| **Salts are stripped before descriptors.** | "Lipitor" resolves to atorvastatin *calcium*; descriptors on the whole salt would inflate MW. The parent is screened and the removal is reported. |
| **Typed error taxonomy; only LLM-fixable errors reach the LLM.** | Timeouts/429/503 are retried with backoff in the adapter, `unsupported_structure` ends gracefully. Only `not_found` / `ambiguous` go to the repair step, and the model may only correct a name. A malformed SMILES is reported as `invalid_smiles`, never guessed, and the model never writes a structure. |
| **Plan-then-execute graph.** | The happy path is exactly 2 LLM calls (cheap planner model, stronger synthesis model), not a growing tool-calling loop. |
| **Tool registry drives the planner schema.** | Adding a screen = registering one function; the planner's `checks` enum updates itself. |
| **Structured outputs, not forced tool calls.** | The 5.5-generation models reject forced `tool_choice`; `output_config.format` JSON schemas are the supported path. |
| **Spend protection in layers.** | Shared password, per-IP rate limit (wrong-password attempts count too), daily USD budget, per-request LLM call cap, input and compound caps, and a console spend limit as the backstop. |

### Definitions used

- **Lipinski:** MW ≤ 500, Crippen logP ≤ 5, HBD ≤ 5, HBA ≤ 10 (RDKit counters). Pass = at most 1 violation.
- **Veber:** TPSA ≤ 140 and rotatable bonds ≤ 10.
- **QED:** Bickerton score 0 to 1 with RDKit default weights; reported with a band, no pass/fail.
- **Ranking:** fewest total violations (across the checks that ran), then higher QED, then lower MW.

### Things found while building (worth knowing)

- **PubChem autocomplete does not fix typos.** It is prefix-based ("ibuprofin" suggests an impurity record). So deterministic fallbacks only normalize names and accept close prefix matches; real misspellings go to the LLM repair step, which is handed the suggestions as hints.
- **Atorvastatin fails Lipinski with 2 violations** (MW 558.7 and Crippen logP 6.3), as expected of a well-known Rule-of-5 violator. The unit tests are anchored to published values (PubChem MW/TPSA, QED literature), not to RDKit's own output.
- Current PubChem property names are `SMILES` / `ConnectivitySMILES`; `CanonicalSMILES` and `IsomericSMILES` are silently dropped.

### Known limitations

- Rule-of-5 and Veber describe passive oral absorption; they say nothing about transporters, metabolism, natural products or macrocycles (warnings are shown for MW > 700 and macrocycles). This is a computational pre-screen, not medical advice.
- Inorganics, metal complexes and very large molecules (> 150 heavy atoms) are reported as unsupported.
- The daily budget counter is in memory (resets on restart); the Anthropic console spend limit is the real backstop.
- Refusal fallbacks (`fallbacks` request parameter) are not enabled; a model refusal is reported as `injection_blocked`.

## Run locally

```bash
# backend
cd backend
python -m venv .venv && .venv/Scripts/activate        # source .venv/bin/activate on macOS/Linux
pip install -r requirements-dev.txt
cp .env.example .env                                   # set ANTHROPIC_API_KEY and APP_PASSWORD
uvicorn app.main:app_factory --factory --reload        # http://localhost:8000
pytest                                                 # no network or API key needed

# frontend
cd frontend
cp .env.example .env
npm install
npm run dev                                            # http://localhost:5173
```

## Step trace ("How this result was produced")

Every response carries a `trace`: an ordered list of events from each stage, tagged as `guardrail`, `llm`, `tool` or `code`. The UI shows it in a collapsed panel under the status banner: a guardrail checklist, a diagram of the path the run took (including the repair loop when it fired), and a step-by-step timeline. LLM steps include the system prompt, the input sent and the model's reply, plus tokens and cost.

Design notes: the trace is built by a per-request `Tracer` on the run context, and `RunContext.call_llm` records every model call and every cap or budget block, so nothing can bypass it. It is returned in the response only; the server does not store it or the request text. Prompts are shown because they contain only the user's own request and the fixed instructions, never credentials.

## Cost vs accuracy audit

`backend/evals/dataset.yaml` holds 42 golden cases (clean, brand names, salts, misspellings, SMILES, beyond-Ro5, unsupported, scope, injection). Identity is checked by InChIKey of the parent molecule; verdicts come from published Rule-of-5 knowledge.

```bash
cd backend
python -m evals.run --config baseline --max-usd 0.50
python -m evals.run --config baseline --config planner_sonnet --config no_fallbacks --config no_repair --max-usd 3
```

This calls the live APIs and spends credits, so `--max-usd` is a hard stop. Results land in `evals/results/`; commit `summary.json` and the in-app audit page shows the table and a cost-vs-pass-rate chart. Configurations: `baseline`, `planner_sonnet` (stronger planner), `no_fallbacks` (skip deterministic name fallbacks), `no_repair` (no LLM repair), `no_numcheck` (no number check).

## Deploy (one Render service)

A single Docker web service serves both the API and the built React app from the same origin, so there is no CORS setup and no second host. The root `Dockerfile` builds the frontend in a Node stage, then copies it into the Python image (`STATIC_DIR`). `render.yaml` is a Blueprint for it.

1. Push the repo to GitHub (`.env` and `key.txt` are gitignored and dockerignored).
2. Render dashboard: **New > Blueprint**, pick the repo. It reads `render.yaml` (Docker, free plan, health check `/api/health`).
3. When prompted, set the two secrets: `ANTHROPIC_API_KEY` and `APP_PASSWORD` (use a long random string; this is the password you email to users).
4. After the first deploy, open the `https://<name>.onrender.com` URL and log in.

Other settings are in `render.yaml`: `DAILY_BUDGET_USD` (in-memory daily cap, resets on restart) and `TRUST_FORWARDED_FOR=true` (the rate limiter reads the client IP from Render's proxy header).

**Free plan caveats**
- The service sleeps after about 15 minutes without traffic; the next request waits for a cold start. An external pinger (for example UptimeRobot, HTTP monitor, 10-minute interval, URL `/api/health`) keeps it awake. Check Render's current free-instance hours and acceptable-use terms before relying on this.
- Rate-limit counters, the daily budget and the telemetry SQLite file live on an ephemeral disk and reset on every restart or redeploy. The Anthropic console spend limit is the real backstop, so set one.
- Never put a secret in a `VITE_` variable. The password is typed by the user and kept in `sessionStorage` only.

For local development against a separately served frontend, set `VITE_API_BASE_URL` and `ALLOWED_ORIGINS` as in `.env.example`.
