import { Fragment, useEffect, useState } from "react";
import { CaseDetail, EvalConfigSummary, EvalsResponse, LiveStats, getEvals, getLive } from "../api";
import CostAccuracyChart, { ChartPoint } from "../components/CostAccuracyChart";

const pct = (v: number | null): string => (v === null ? "-" : `${(v * 100).toFixed(0)}%`);
const usd = (v: number | null, d = 4): string => (v === null ? "-" : `$${v.toFixed(d)}`);

function Counts({ data }: { data: Record<string, number> }) {
  const entries = Object.entries(data);
  if (!entries.length) return <span className="muted">none</span>;
  return (
    <>
      {entries.map(([k, v], i) => (
        <span key={k}>
          {i > 0 && ", "}
          {k} ×{v}
        </span>
      ))}
    </>
  );
}

function CaseList({ cases }: { cases: CaseDetail[] }) {
  // Failures first, so the pattern is visible without scrolling.
  const sorted = [...cases].sort((a, b) => Number(a.passed) - Number(b.passed) || a.id.localeCompare(b.id));
  return (
    <ul className="cases">
      {sorted.map((c) => (
        <li key={c.id} className={`case ${c.passed ? "pass" : "fail"}`}>
          <div className="case-head">
            {c.passed ? (
              <span className="badge good">
                <span aria-hidden="true">✓</span> Pass
              </span>
            ) : (
              <span className="badge bad">
                <span aria-hidden="true">✕</span> Fail
              </span>
            )}
            <code>{c.id}</code>
            <span className="muted small">
              {usd(c.usd, 5)} · {c.llm_calls} LLM call{c.llm_calls === 1 ? "" : "s"}
              {c.repair_attempts > 0 && ` · ${c.repair_attempts} repair`} · {(c.latency_ms / 1000).toFixed(1)} s
            </span>
          </div>
          <p className="case-query">“{c.query}”</p>
          <p className="muted small">
            <strong>Expected:</strong> {c.expected.join(" · ")}
          </p>
          <p className="muted small">
            <strong>Result:</strong> {c.status}
            {c.errors.length > 0 && ` · errors seen: ${c.errors.join(", ")}`}
          </p>
          {c.failed.length > 0 && (
            <ul className="why">
              {c.failed.map((f) => (
                <li key={f.check}>
                  <span aria-hidden="true">✕</span> <strong>{f.label}</strong>
                  {f.expected !== undefined && (
                    <>
                      : expected {f.expected}, got {f.actual}
                    </>
                  )}
                </li>
              ))}
            </ul>
          )}
        </li>
      ))}
    </ul>
  );
}

function FailurePatterns({
  name,
  cfg,
  info,
  names,
  onPick,
}: {
  name: string;
  cfg: EvalConfigSummary;
  info: Record<string, string>;
  names: string[];
  onPick: (n: string) => void;
}) {
  const [open, setOpen] = useState<Set<string>>(new Set());
  const cats = Object.entries(cfg.pass_by_category);
  const detailed = !!cfg.cases;
  const toggle = (cat: string) =>
    setOpen((prev) => {
      const next = new Set(prev);
      if (next.has(cat)) next.delete(cat);
      else next.add(cat);
      return next;
    });
  return (
    <section className="card">
      <div className="row between">
        <h2>Failure patterns ({name})</h2>
        {names.length > 1 && (
          <label className="small">
            Configuration{" "}
            <select value={name} onChange={(e) => onPick(e.target.value)}>
              {names.map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          </label>
        )}
      </div>
      <dl className="kv">
        <dt>Unrecovered</dt>
        <dd>
          <Counts data={cfg.unrecovered_failures} />
        </dd>
        <dt>Recovered by retry/repair</dt>
        <dd>
          <Counts data={cfg.recovered_failures} />
        </dd>
        <dt>Cases that needed repair</dt>
        <dd>{cfg.repaired_cases}</dd>
      </dl>
      <p className="muted small">
        “Unrecovered” counts every error that ended a request, including ones the test cases expect (for example a
        refusal or an unsupported structure). A case fails only when its result differs from what it expected.
      </p>
      {detailed && (
        <div className="row small cat-controls">
          <button type="button" className="linklike" onClick={() => setOpen(new Set(cats.map(([c]) => c)))}>
            Expand all
          </button>
          <button type="button" className="linklike" onClick={() => setOpen(new Set())}>
            Collapse all
          </button>
          <span className="muted">Select a category to see the exact requests we tested.</span>
        </div>
      )}
      <table className="cat-table">
        <caption className="sr-only">Pass rate by case category ({name})</caption>
        <thead>
          <tr>
            <th scope="col">Category</th>
            <th scope="col" className="num">
              Passed
            </th>
          </tr>
        </thead>
        <tbody>
          {cats.map(([cat, v]) => {
            const isOpen = open.has(cat);
            const failed = v.total - v.passed;
            const cases = (cfg.cases ?? []).filter((c) => c.category === cat);
            const label = cat.replace(/_/g, " ");
            return (
              <Fragment key={cat}>
                <tr className={failed > 0 ? "has-fail" : undefined}>
                  <th scope="row">
                    {detailed ? (
                      <button
                        type="button"
                        className="cat-toggle"
                        aria-expanded={isOpen}
                        aria-controls={`cat-${cat}`}
                        onClick={() => toggle(cat)}
                      >
                        <span aria-hidden="true">{isOpen ? "▾" : "▸"}</span> {label}
                      </button>
                    ) : (
                      label
                    )}
                    {info[cat] && <div className="muted small cat-desc">{info[cat]}</div>}
                  </th>
                  <td className="num">
                    {v.passed} / {v.total}
                    {failed > 0 && (
                      <>
                        {" "}
                        <span className="badge bad">
                          <span aria-hidden="true">✕</span> {failed} failed
                        </span>
                      </>
                    )}
                  </td>
                </tr>
                {isOpen && (
                  <tr className="cat-detail">
                    <td colSpan={2} id={`cat-${cat}`}>
                      <CaseList cases={cases} />
                    </td>
                  </tr>
                )}
              </Fragment>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}

export default function AuditPage({
  password,
  onAuthError,
}: {
  password: string;
  onAuthError: (e: unknown) => void;
}) {
  const [evals, setEvals] = useState<EvalsResponse | null>(null);
  const [live, setLive] = useState<LiveStats | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cfgName, setCfgName] = useState("baseline");

  useEffect(() => {
    let cancelled = false;
    Promise.all([getEvals(password), getLive(password)])
      .then(([e, l]) => {
        if (!cancelled) {
          setEvals(e);
          setLive(l);
        }
      })
      .catch((e) => {
        if (cancelled) return;
        onAuthError(e);
        setError(e instanceof Error ? e.message : "Could not load audit data.");
      });
    return () => {
      cancelled = true;
    };
  }, [password, onAuthError]);

  if (error)
    return (
      <p role="alert" className="error-text">
        {error}
      </p>
    );
  if (!evals || !live) return <p className="muted">Loading...</p>;

  const configs = evals.available ? Object.entries(evals.configs) : [];
  const points: ChartPoint[] = configs.map(([name, c]) => ({
    name,
    usdPer100: c.usd_per_100_queries,
    passRate: c.pass_rate,
    baseline: name === "baseline",
  }));
  const names = configs.map(([n]) => n);
  const shownName = names.includes(cfgName) ? cfgName : names[0];
  const shown = evals.available && shownName ? evals.configs[shownName] : undefined;

  return (
    <div className="stack">
      <section className="card">
        <h2>Evaluation: cost vs accuracy</h2>
        {!evals.available ? (
          <p className="muted">
            No evaluation results have been published yet. Run <code>python -m evals.run</code> in the backend and
            commit <code>evals/results/summary.json</code>.
          </p>
        ) : (
          <>
            <p className="muted small">
              {evals.dataset_size} golden cases · generated {evals.generated_at.slice(0, 10)} · prices as of{" "}
              {evals.prices_as_of} · eval spend ${evals.total_usd.toFixed(3)}
              {evals.truncated && " · TRUNCATED by spend cap: some cases were not run"}
            </p>
            <CostAccuracyChart points={points} />
            <table>
              <caption className="sr-only">Results per configuration</caption>
              <thead>
                <tr>
                  <th scope="col">Configuration</th>
                  <th scope="col" className="num">
                    Passed
                  </th>
                  <th scope="col" className="num">
                    $/100 queries
                  </th>
                  <th scope="col" className="num">
                    $/passed case
                  </th>
                  <th scope="col" className="num">
                    LLM calls
                  </th>
                  <th scope="col" className="num">
                    p50 / p95 ms
                  </th>
                  <th scope="col" className="num">
                    Resolution
                  </th>
                  <th scope="col" className="num">
                    Verdicts
                  </th>
                  <th scope="col" className="num">
                    Check P / R
                  </th>
                </tr>
              </thead>
              <tbody>
                {configs.map(([name, c]) => (
                  <tr key={name}>
                    <th scope="row">
                      {name}
                      <div className="muted small">
                        {c.models.planner} → {c.models.synthesis}
                      </div>
                    </th>
                    <td className="num">{pct(c.pass_rate)}</td>
                    <td className="num">{usd(c.usd_per_100_queries, 3)}</td>
                    <td className="num">{usd(c.usd_per_passed_case)}</td>
                    <td className="num">{c.avg_llm_calls}</td>
                    <td className="num">
                      {c.p50_latency_ms.toFixed(0)} / {c.p95_latency_ms.toFixed(0)}
                    </td>
                    <td className="num">{pct(c.resolution_accuracy)}</td>
                    <td className="num">{pct(c.verdict_accuracy)}</td>
                    <td className="num">
                      {pct(c.check_precision)} / {pct(c.check_recall)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </section>

      {shown && evals.available && (
        <FailurePatterns
          name={shownName}
          cfg={shown}
          info={evals.category_info ?? {}}
          names={names}
          onPick={setCfgName}
        />
      )}

      <section className="card">
        <h2>Live usage (this server since last restart or deploy)</h2>
        <dl className="kv">
          <dt>Requests</dt>
          <dd>{live.requests}</dd>
          <dt>Total / average cost</dt>
          <dd>
            {usd(live.total_usd, 5)} / {usd(live.avg_usd, 5)}
          </dd>
          <dt>Latency p50 / p95</dt>
          <dd>
            {live.p50_latency_ms.toFixed(0)} / {live.p95_latency_ms.toFixed(0)} ms
          </dd>
          <dt>Average LLM calls</dt>
          <dd>{live.avg_llm_calls}</dd>
          <dt>Daily budget used</dt>
          <dd>
            {usd(live.spent_today_usd, 4)} of {usd(live.daily_budget_usd, 2)}
          </dd>
          <dt>Outcomes</dt>
          <dd>
            <Counts data={live.by_status} />
          </dd>
          <dt>Unrecovered failures</dt>
          <dd>
            <Counts data={live.unrecovered_failures} />
          </dd>
        </dl>
      </section>
    </div>
  );
}
