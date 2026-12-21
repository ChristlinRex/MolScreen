import { ReactNode, useRef, useState } from "react";
import { LLMTrace, ScreenResponse, TraceEvent } from "../api";

const LANE_LABEL: Record<TraceEvent["lane"], string> = {
  guardrail: "Guardrail",
  llm: "LLM",
  tool: "Tool",
  code: "Code",
};

const STATUS: Record<TraceEvent["status"], { icon: string; text: string }> = {
  ok: { icon: "✓", text: "passed" },
  info: { icon: "i", text: "note" },
  warn: { icon: "⚠", text: "warning" },
  error: { icon: "✕", text: "problem" },
};

const PHASES: { key: string; title: string; nodes: string[] }[] = [
  { key: "intake", title: "1. Intake and guardrails", nodes: ["intake"] },
  { key: "planner", title: "2. Planning", nodes: ["planner"] },
  { key: "compound", title: "3. Each compound", nodes: ["resolve", "repair", "screen", "fail"] },
  { key: "rank", title: "4. Ranking", nodes: ["rank"] },
  { key: "synthesize", title: "5. Narrative and consistency check", nodes: ["synthesize"] },
];

function fmtValue(v: unknown): string {
  if (v === null || v === undefined) return "-";
  if (Array.isArray(v)) return v.length ? v.map(fmtValue).join(", ") : "none";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

function prettyJson(text: string): string {
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
}

function PromptBlock({ llm }: { llm: LLMTrace }) {
  return (
    <div className="llm-block">
      <p className="muted small">
        {llm.model} · effort {llm.effort} · {llm.input_tokens.toLocaleString()} in /{" "}
        {llm.output_tokens.toLocaleString()} out tokens · ${llm.usd.toFixed(5)}
        {llm.stop_reason ? ` · stop: ${llm.stop_reason}` : ""}
      </p>
      {(
        [
          ["System prompt", llm.system],
          ["Input sent", llm.user],
          ["Model response", llm.response ? prettyJson(llm.response) : "(no content returned)"],
        ] as const
      ).map(([label, text]) => (
        <details key={label} className="prompt">
          <summary>{label}</summary>
          <pre tabIndex={0}>{text}</pre>
        </details>
      ))}
    </div>
  );
}

function EventRow({
  e,
  highlight,
  rowRef,
}: {
  e: TraceEvent;
  highlight: boolean;
  rowRef: (el: HTMLLIElement | null) => void;
}) {
  const entries = Object.entries(e.data);
  const meta = [
    e.ms !== null ? `${e.ms.toFixed(0)} ms` : null,
    e.llm ? `$${e.llm.usd.toFixed(5)}` : null,
  ].filter(Boolean);
  return (
    <li ref={rowRef} className={`ev ${e.status}${highlight ? " focus" : ""}`} data-node={e.node}>
      <span className={`lane ${e.lane}`}>{LANE_LABEL[e.lane]}</span>
      <div className="ev-main">
        <div className="ev-title">
          <span className={`ev-icon ${e.status}`} aria-hidden="true">
            {STATUS[e.status].icon}
          </span>
          <span className="sr-only">{STATUS[e.status].text}: </span>
          <strong>{e.title}</strong>
          {meta.length > 0 && <span className="muted small"> · {meta.join(" · ")}</span>}
        </div>
        {e.detail && <p className="muted small ev-detail">{e.detail}</p>}
        {entries.length > 0 && (
          <details className="ev-data">
            <summary>Values</summary>
            <dl className="kv-list">
              {entries.map(([k, v]) => (
                <div key={k}>
                  <dt>{k.replace(/_/g, " ")}</dt>
                  <dd>{fmtValue(v)}</dd>
                </div>
              ))}
            </dl>
          </details>
        )}
        {e.llm && <PromptBlock llm={e.llm} />}
      </div>
    </li>
  );
}

// ---------- path diagram ----------

interface NodeDef {
  id: string;
  label: string;
  sub: string;
  x: number;
  y: number;
}

const W = 100;
const H = 48;
const NODES: NodeDef[] = [
  { id: "intake", label: "Intake", sub: "guardrails", x: 10, y: 70 },
  { id: "planner", label: "Planner", sub: "LLM", x: 150, y: 70 },
  { id: "resolve", label: "Resolve", sub: "tool + code", x: 310, y: 70 },
  { id: "screen", label: "Screen", sub: "code", x: 460, y: 70 },
  { id: "repair", label: "Repair", sub: "LLM", x: 310, y: 160 },
  { id: "fail", label: "Give up", sub: "code", x: 460, y: 160 },
  { id: "rank", label: "Rank", sub: "code", x: 610, y: 70 },
  { id: "synthesize", label: "Narrative", sub: "LLM + check", x: 750, y: 70 },
];

interface NodeStats {
  visits: number;
  worst: "ok" | "warn" | "error";
  skipped: boolean;
}

function nodeStats(trace: TraceEvent[]): Record<string, NodeStats> {
  const out: Record<string, NodeStats> = {};
  for (const n of NODES) out[n.id] = { visits: 0, worst: "ok", skipped: false };
  const screened = new Set<string>();
  for (const e of trace) {
    const s = out[e.node];
    if (!s) continue;
    if (e.status === "error") s.worst = "error";
    else if (e.status === "warn" && s.worst === "ok") s.worst = "warn";
    switch (e.node) {
      case "intake":
        s.visits = 1;
        break;
      case "planner":
      case "repair":
      case "synthesize":
        if (e.lane === "llm") s.visits += 1;
        else if (s.visits === 0) s.visits = 1;
        break;
      case "resolve":
        if (e.title === "Look up in PubChem" || e.title === "Use the SMILES as given") s.visits += 1;
        else if (s.visits === 0) s.visits = 1;
        break;
      case "screen":
        screened.add(e.compound ?? "");
        s.visits = screened.size;
        break;
      case "fail":
        s.visits += 1;
        break;
      default:
        s.visits = Math.max(s.visits, 1);
    }
    if (e.title === "Ranking skipped" || e.title === "Summary skipped") s.skipped = true;
  }
  return out;
}

function PathDiagram({
  trace,
  focusNode,
  onPick,
}: {
  trace: TraceEvent[];
  focusNode: string | null;
  onPick: (id: string) => void;
}) {
  const stats = nodeStats(trace);
  const used = (id: string) => stats[id].visits > 0;
  const routed = (node: string, route: string) =>
    trace.some((e) => e.node === node && e.data.route === route);
  const edges: { d: string; on: boolean }[] = [
    { d: "M110 94 H148", on: used("planner") },
    { d: "M250 94 H308", on: used("resolve") },
    { d: "M410 94 H458", on: used("screen") },
    { d: "M560 94 H608", on: used("screen") && used("rank") },
    { d: "M710 94 H748", on: used("synthesize") },
    { d: "M340 118 V158", on: used("repair") },
    { d: "M380 160 V120", on: routed("repair", "resolve") },
    { d: "M410 184 H458", on: routed("repair", "fail") },
    { d: "M400 118 L478 158", on: routed("resolve", "fail") },
    { d: "M560 184 H660 V120", on: used("fail") && used("rank") },
  ];
  const path = NODES.filter((n) => used(n.id)).map((n) => n.label);
  return (
    <div className="diagram-wrap">
      <svg
        className="diagram"
        viewBox="0 0 870 236"
        role="group"
        aria-label={`Path taken through the pipeline: ${path.join(", ")}.`}
      >
        <defs>
          <marker id="arr-on" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
            <path d="M0 0 L8 4 L0 8 z" className="arrow on" />
          </marker>
          <marker id="arr-off" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
            <path d="M0 0 L8 4 L0 8 z" className="arrow off" />
          </marker>
        </defs>
        <rect className="group-box" x="292" y="34" width="288" height="190" rx="10" />
        <text className="group-label" x="302" y="52">
          Per compound, in parallel
        </text>
        {edges.map((e, i) => (
          <path
            key={i}
            d={e.d}
            className={`edge ${e.on ? "on" : "off"}`}
            fill="none"
            markerEnd={`url(#arr-${e.on ? "on" : "off"})`}
          />
        ))}
        {NODES.map((n) => {
          const s = stats[n.id];
          const state = s.visits === 0 ? "off" : s.skipped ? "skip" : s.worst;
          const mark = state === "off" ? "–" : state === "skip" ? "–" : STATUS[state === "ok" ? "ok" : state].icon;
          const label = `${n.label}, ${n.sub}, ${
            s.visits === 0 ? "not used" : s.skipped ? "skipped" : `${s.visits} time${s.visits > 1 ? "s" : ""}`
          }. Show its steps.`;
          return (
            <g
              key={n.id}
              className={`dnode ${state}${focusNode === n.id ? " picked" : ""}`}
              role="button"
              tabIndex={0}
              aria-label={label}
              aria-pressed={focusNode === n.id}
              onClick={() => onPick(n.id)}
              onKeyDown={(ev) => {
                if (ev.key === "Enter" || ev.key === " ") {
                  ev.preventDefault();
                  onPick(n.id);
                }
              }}
            >
              <rect x={n.x} y={n.y} width={W} height={H} rx="8" />
              <text className="dname" x={n.x + 12} y={n.y + 20}>
                {n.label}
              </text>
              <text className="dsub" x={n.x + 12} y={n.y + 36}>
                {n.sub}
              </text>
              <text className="dmark" x={n.x + W - 12} y={n.y + 20} textAnchor="end">
                {mark}
              </text>
              {s.visits > 1 && (
                <text className="dcount" x={n.x + W - 12} y={n.y + 36} textAnchor="end">
                  ×{s.visits}
                </text>
              )}
            </g>
          );
        })}
      </svg>
      <p className="muted small">
        Highlighted boxes and arrows were used in this run; dashed ones were not needed. Select a box to jump to its
        steps below.
      </p>
    </div>
  );
}

// ---------- main panel ----------

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="phase">
      <h4>{title}</h4>
      {children}
    </section>
  );
}

export default function TracePanel({ result }: { result: ScreenResponse }) {
  const trace = result.trace ?? [];
  const [focusNode, setFocusNode] = useState<string | null>(null);
  const [focusSeq, setFocusSeq] = useState<number | null>(null);
  const [showRaw, setShowRaw] = useState(false);
  const [open, setOpen] = useState(false);
  const rows = useRef(new Map<number, HTMLLIElement>());
  if (trace.length === 0) return null;

  const guard = trace.filter((e) => e.lane === "guardrail");
  const triggered = guard.filter((e) => e.status === "warn" || e.status === "error").length;
  const llmCalls = trace.filter((e) => e.lane === "llm").length;
  const repairs = trace.filter((e) => e.node === "repair" && e.lane === "llm").length;
  const t = result.telemetry;

  const scrollTo = (el: HTMLLIElement | undefined) => el?.scrollIntoView({ behavior: "smooth", block: "center" });

  const pickNode = (id: string) => {
    const next = focusNode === id ? null : id;
    setFocusNode(next);
    setFocusSeq(null);
    if (next) scrollTo(trace.filter((e) => e.node === id).map((e) => rows.current.get(e.seq)).find(Boolean));
  };
  const pickGuard = (seq: number) => {
    setFocusSeq(seq);
    setFocusNode(null);
    scrollTo(rows.current.get(seq));
  };

  const renderEvents = (events: TraceEvent[]) => (
    <ol className="timeline">
      {events.map((e) => (
        <EventRow
          key={e.seq}
          e={e}
          highlight={focusSeq === e.seq || (focusNode !== null && e.node === focusNode)}
          rowRef={(el) => {
            if (el) rows.current.set(e.seq, el);
            else rows.current.delete(e.seq);
          }}
        />
      ))}
    </ol>
  );

  const summary = [
    `${trace.length} steps`,
    `${llmCalls} LLM call${llmCalls === 1 ? "" : "s"}`,
    `${guard.length} guardrail checks${triggered ? ` (${triggered} triggered)` : ""}`,
    repairs ? `${repairs} self-correction${repairs === 1 ? "" : "s"}` : null,
    `$${t.usd.toFixed(4)}`,
    `${(t.latency_ms / 1000).toFixed(1)} s`,
  ]
    .filter(Boolean)
    .join(" · ");

  return (
    <details className="card trace" onToggle={(ev) => setOpen((ev.currentTarget as HTMLDetailsElement).open)}>
      <summary>
        <span>
          <strong>How this result was produced</strong>
          <span className="trace-hint"> - click here to {open ? "collapse" : "expand"}</span>
        </span>
        <span className="muted small trace-summary">{summary}</span>
      </summary>

      <div className="trace-body">
        <p className="muted small">
          The model plans and explains; code looks up, computes and ranks. Each step below says which one did the work.
          Prompts are shown exactly as sent. The server does not store the text of your request.
        </p>

        <h3>Guardrails</h3>
        <ul className="guard-chips">
          {guard.map((e) => (
            <li key={e.seq}>
              <button type="button" className={`gchip ${e.status}`} onClick={() => pickGuard(e.seq)}>
                <span aria-hidden="true">{STATUS[e.status].icon}</span>
                <span className="sr-only">{STATUS[e.status].text}: </span> {e.title}
              </button>
            </li>
          ))}
        </ul>

        <h3>Path taken</h3>
        <PathDiagram trace={trace} focusNode={focusNode} onPick={pickNode} />

        <h3>Step by step</h3>
        {PHASES.map((ph) => {
          const events = trace.filter((e) => ph.nodes.includes(e.node));
          if (events.length === 0) return null;
          if (ph.key !== "compound") {
            return (
              <Section key={ph.key} title={ph.title}>
                {renderEvents(events)}
              </Section>
            );
          }
          const names = Array.from(new Set(events.map((e) => e.compound ?? "")));
          return (
            <Section key={ph.key} title={ph.title}>
              {names.map((name) => (
                <div key={name} className="compound-trace">
                  <h5>{name || "Compound"}</h5>
                  {renderEvents(events.filter((e) => (e.compound ?? "") === name))}
                </div>
              ))}
            </Section>
          );
        })}

        <details className="raw" onToggle={(ev) => setShowRaw((ev.currentTarget as HTMLDetailsElement).open)}>
          <summary>Raw trace (JSON)</summary>
          {showRaw && <pre tabIndex={0}>{JSON.stringify(trace, null, 2)}</pre>}
        </details>
      </div>
    </details>
  );
}
