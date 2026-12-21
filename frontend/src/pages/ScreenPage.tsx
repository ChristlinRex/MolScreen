import { useEffect, useRef, useState } from "react";
import { ApiError, ScreenResponse, screen } from "../api";
import ResultView from "../components/ResultView";

const EXAMPLES = [
  "Compare Lipitor and Ibuprofen for oral bioavailability and rank their drug-likeness",
  "Does cyclosporine satisfy Lipinski's rule of five?",
  "Rank aspirin, ibuprofen and caffeine by drug-likeness",
  "Only run the Veber test on metformin",
];

const MAX_CHARS = 500;
const SLOW_HINT_MS = 8000;

interface Props {
  password: string;
  onAuthError: (e: unknown) => void;
}

export default function ScreenPage({ password, onAuthError }: Props) {
  const [query, setQuery] = useState("");
  const [busy, setBusy] = useState(false);
  const [slow, setSlow] = useState(false);
  const [result, setResult] = useState<ScreenResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => () => abort.current?.abort(), []);

  async function run() {
    const q = query.trim();
    if (!q || busy) return;
    abort.current?.abort();
    const controller = new AbortController();
    abort.current = controller;
    setBusy(true);
    setSlow(false);
    setError(null);
    // A sleeping free-tier host can take a while to wake; tell the user instead of looking frozen.
    const slowTimer = window.setTimeout(() => setSlow(true), SLOW_HINT_MS);
    const hardTimeout = window.setTimeout(() => controller.abort(), 120_000);
    try {
      setResult(await screen(q, password, controller.signal));
    } catch (e) {
      if (e instanceof DOMException && e.name === "AbortError") {
        setError("The request took too long and was cancelled. Please try again.");
      } else {
        onAuthError(e);
        setError(e instanceof ApiError ? e.message : "Something went wrong.");
      }
    } finally {
      window.clearTimeout(slowTimer);
      window.clearTimeout(hardTimeout);
      setBusy(false);
      setSlow(false);
    }
  }

  return (
    <div className="stack">
      <section className="card">
        <label htmlFor="q" className="label">
          Describe what you want screened
        </label>
        <textarea
          id="q"
          rows={3}
          maxLength={MAX_CHARS}
          value={query}
          placeholder="e.g. Compare Lipitor and Ibuprofen for oral bioavailability and rank them"
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) run();
          }}
        />
        <div className="row between">
          <span className="muted small">
            {query.length}/{MAX_CHARS} · Ctrl+Enter to run
          </span>
          <button className="primary" onClick={run} disabled={busy || !query.trim()}>
            {busy ? "Screening..." : "Run screen"}
          </button>
        </div>
        <div className="chips" aria-label="Example requests">
          {EXAMPLES.map((ex) => (
            <button key={ex} className="chip" onClick={() => setQuery(ex)} disabled={busy}>
              {ex}
            </button>
          ))}
        </div>
      </section>

      <div aria-live="polite">
        {busy && (
          <p className="muted">
            Working on it...{" "}
            {slow && "The server may be waking up after a period of inactivity; this can take up to a minute."}
          </p>
        )}
        {error && (
          <p role="alert" className="error-text">
            {error}
          </p>
        )}
      </div>

      {result && <ResultView result={result} />}
    </div>
  );
}
