import TracePanel from "./TracePanel";
import { CheckResult, CompoundOutcome, ErrorInfo, ScreenResponse, Telemetry } from "../api";

const CHECK_TITLES: Record<string, string> = {
  lipinski: "Lipinski Rule of Five",
  veber: "Veber rules",
  qed: "QED drug-likeness",
};

function Verdict({ passed }: { passed: boolean | null }) {
  if (passed === null) return null;
  return passed ? (
    <span className="badge good">
      <span aria-hidden="true">✓</span> Pass
    </span>
  ) : (
    <span className="badge bad">
      <span aria-hidden="true">✕</span> Fail
    </span>
  );
}

function svgSrc(svg: string): string {
  // Rendered through <img>, never innerHTML, so the markup cannot run script.
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

function CheckTable({ result }: { result: CheckResult }) {
  return (
    <div className="check">
      <div className="row between">
        <h4>{CHECK_TITLES[result.check] ?? result.check}</h4>
        {result.score !== null ? (
          <span className="score">{result.score.toFixed(2)}</span>
        ) : (
          <Verdict passed={result.passed} />
        )}
      </div>
      <table className="mini">
        <thead>
          <tr>
            <th scope="col">Property</th>
            <th scope="col" className="num">
              Value
            </th>
            <th scope="col" className="num">
              Limit
            </th>
          </tr>
        </thead>
        <tbody>
          {result.metrics.map((m) => (
            <tr key={m.name} className={m.violated ? "violated" : undefined}>
              <th scope="row">
                {m.name}
                {m.violated && <span className="sr-only"> (violates limit)</span>}
              </th>
              <td className="num">{m.value}</td>
              <td className="num">{m.threshold !== null ? `${m.operator} ${m.threshold}` : "-"}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted small">{result.explanations.join(" · ")}</p>
    </div>
  );
}

function CompoundCard({ c }: { c: CompoundOutcome }) {
  if (c.status === "failed") {
    return (
      <article className="card compound failed">
        <h3>{c.mention}</h3>
        <p className="badge bad">
          <span aria-hidden="true">✕</span> Could not be screened
        </p>
        <ul className="plain">
          {c.errors.map((e, i) => (
            <li key={i}>
              {e.message} <span className="muted small">({e.error_class})</span>
            </li>
          ))}
        </ul>
      </article>
    );
  }
  return (
    <article className="card compound">
      <div className="compound-head">
        {c.svg && <img className="structure" alt={`Structure of ${c.name ?? c.mention}`} src={svgSrc(c.svg)} />}
        <div>
          <h3>{c.name ?? c.mention}</h3>
          <p className="muted small">
            You wrote “{c.mention}”
            {c.cid !== null && (
              <>
                {" · "}
                <a href={`https://pubchem.ncbi.nlm.nih.gov/compound/${c.cid}`} target="_blank" rel="noreferrer">
                  PubChem CID {c.cid}
                </a>
              </>
            )}
            {c.resolved_via && ` · resolved via ${c.resolved_via.replace("_", " ")}`}
            {c.repair_attempts > 0 && ` · auto-corrected (${c.repair_attempts} repair step${c.repair_attempts > 1 ? "s" : ""})`}
          </p>
          {c.ambiguity_note && <p className="note">{c.ambiguity_note}</p>}
          {c.standardization?.notes.map((n) => (
            <p key={n} className="note">
              {n}
            </p>
          ))}
          {c.standardization?.warnings.map((w) => (
            <p key={w} className="note warn">
              <span aria-hidden="true">⚠</span> {w}
            </p>
          ))}
        </div>
      </div>
      <div className="checks">
        {Object.values(c.checks).map((r) => (
          <CheckTable key={r.check} result={r} />
        ))}
      </div>
    </article>
  );
}

function ErrorList({ errors }: { errors: ErrorInfo[] }) {
  if (!errors.length) return null;
  return (
    <details className="card">
      <summary>Recovery log ({errors.length})</summary>
      <table className="mini">
        <thead>
          <tr>
            <th scope="col">Compound</th>
            <th scope="col">Stage</th>
            <th scope="col">Issue</th>
            <th scope="col">Outcome</th>
          </tr>
        </thead>
        <tbody>
          {errors.map((e, i) => (
            <tr key={i}>
              <td>{e.compound ?? "-"}</td>
              <td>{e.stage}</td>
              <td>
                {e.message} <span className="muted small">({e.error_class})</span>
              </td>
              <td>{e.recovered ? "Recovered" : "Not recovered"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}

function TelemetryStrip({ t }: { t: Telemetry }) {
  const tokens = t.input_tokens + t.output_tokens;
  return (
    <section className="card telemetry" aria-label="Cost and performance">
      <dl>
        <div>
          <dt>Cost</dt>
          <dd>${t.usd.toFixed(5)}</dd>
        </div>
        <div>
          <dt>LLM calls</dt>
          <dd>{t.llm_calls}</dd>
        </div>
        <div>
          <dt>Tokens</dt>
          <dd>
            {tokens.toLocaleString()}{" "}
            <span className="muted small">
              ({t.input_tokens.toLocaleString()} in / {t.output_tokens.toLocaleString()} out)
            </span>
          </dd>
        </div>
        <div>
          <dt>Latency</dt>
          <dd>{(t.latency_ms / 1000).toFixed(2)} s</dd>
        </div>
        <div>
          <dt>PubChem calls</dt>
          <dd>{t.pubchem_calls}</dd>
        </div>
      </dl>
      {t.per_node.length > 0 && (
        <details>
          <summary>Per-step breakdown</summary>
          <table className="mini">
            <thead>
              <tr>
                <th scope="col">Step</th>
                <th scope="col" className="num">
                  Time (ms, summed)
                </th>
                <th scope="col" className="num">
                  LLM calls
                </th>
                <th scope="col" className="num">
                  Tokens in/out
                </th>
                <th scope="col" className="num">
                  USD
                </th>
              </tr>
            </thead>
            <tbody>
              {t.per_node.map((n) => (
                <tr key={n.node}>
                  <th scope="row">{n.node}</th>
                  <td className="num">{n.latency_ms.toFixed(0)}</td>
                  <td className="num">{n.llm_calls}</td>
                  <td className="num">
                    {n.input_tokens}/{n.output_tokens}
                  </td>
                  <td className="num">{n.usd.toFixed(5)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
    </section>
  );
}

export default function ResultView({ result }: { result: ScreenResponse }) {
  const statusText = { ok: "Completed", partial: "Completed with problems", failed: "Could not complete" }[result.status];
  return (
    <div className="stack">
      <div className={`banner ${result.status}`} role="status">
        <strong>{statusText}</strong>
        {result.message && <span> · {result.message}</span>}
        {result.plan && (
          <span className="muted small"> · checks run: {result.plan.checks.join(", ") || "none"}</span>
        )}
      </div>

      <TracePanel result={result} />

      {result.synthesis && (
        <section className="card">
          <h2>Summary</h2>
          <p>{result.synthesis.summary}</p>
          {result.synthesis.tradeoffs.length > 0 && (
            <ul>
              {result.synthesis.tradeoffs.map((t) => (
                <li key={t}>{t}</li>
              ))}
            </ul>
          )}
          {result.synthesis.recommendation && (
            <p>
              <strong>{result.synthesis.recommendation}</strong>
            </p>
          )}
          <p className="muted small">
            {result.synthesis.source === "llm"
              ? "Narrative written by the model from computed values."
              : "Standard summary generated from computed values (the model's text failed a consistency check or was unavailable)."}
          </p>
        </section>
      )}

      {result.ranking.length > 0 && (
        <section className="card">
          <h2>Ranking</h2>
          <table>
            <thead>
              <tr>
                <th scope="col">Rank</th>
                <th scope="col">Compound</th>
                <th scope="col" className="num">
                  Rule violations
                </th>
                <th scope="col" className="num">
                  QED
                </th>
                <th scope="col" className="num">
                  MW
                </th>
              </tr>
            </thead>
            <tbody>
              {result.ranking.map((r) => (
                <tr key={r.name}>
                  <th scope="row">{r.rank}</th>
                  <td>{r.name}</td>
                  <td className="num">{r.total_violations}</td>
                  <td className="num">{r.qed !== null ? r.qed.toFixed(2) : "-"}</td>
                  <td className="num">{r.mw !== null ? r.mw.toFixed(1) : "-"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">Ordered by fewest rule violations, then higher QED, then lower molecular weight.</p>
        </section>
      )}

      {result.compounds.map((c, i) => (
        <CompoundCard key={`${c.mention}-${i}`} c={c} />
      ))}

      {result.synthesis && result.synthesis.caveats.length > 0 && (
        <section className="card">
          <h2>Caveats</h2>
          <ul>
            {result.synthesis.caveats.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ul>
        </section>
      )}

      <ErrorList errors={result.errors} />
      <TelemetryStrip t={result.telemetry} />
    </div>
  );
}
