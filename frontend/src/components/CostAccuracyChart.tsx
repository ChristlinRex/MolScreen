import { useMemo, useState } from "react";

export interface ChartPoint {
  name: string;
  usdPer100: number; // x
  passRate: number; // y, 0..1
  baseline: boolean;
}

const W = 640;
const H = 340;
const M = { l: 56, r: 28, t: 16, b: 52 };
const PW = W - M.l - M.r;
const PH = H - M.t - M.b;
const LABEL_GAP = 15; // minimum vertical distance between labels, px

function niceMax(v: number): number {
  if (v <= 0) return 0.01;
  const pow = Math.pow(10, Math.floor(Math.log10(v)));
  const n = v / pow;
  const step = n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10;
  return step * pow;
}

function fmtUsd(v: number): string {
  return v >= 1 ? v.toFixed(2) : v >= 0.01 ? v.toFixed(3) : v.toFixed(4);
}

// One precision for every tick on an axis, chosen from the axis maximum.
function tickFmt(max: number): (v: number) => string {
  const d = max >= 10 ? 0 : max >= 1 ? 2 : max >= 0.1 ? 3 : 4;
  return (v) => `$${v.toFixed(d)}`;
}

// The y axis is zoomed to the data (down to a round lower bound) so a cluster of similar
// configurations stays readable. Ticks are always labelled, so the zoom is visible.
function yRange(points: ChartPoint[]): { lo: number; ticks: number[] } {
  const min = Math.min(...points.map((p) => p.passRate), 1);
  const lo = Math.max(0, Math.floor((min - 0.1) * 10) / 10);
  const range = 1 - lo;
  const stepPct = range <= 0.3 ? 5 : range <= 0.6 ? 10 : 25;
  const ticks: number[] = [];
  for (let pct = Math.round(lo * 100); pct <= 100; pct += stepPct) ticks.push(pct / 100);
  if (ticks[ticks.length - 1] !== 1) ticks.push(1);
  return { lo, ticks };
}

export default function CostAccuracyChart({ points }: { points: ChartPoint[] }) {
  const [active, setActive] = useState<number | null>(null);

  const geo = useMemo(() => {
    const xMax = niceMax(Math.max(...points.map((p) => p.usdPer100), 0) * 1.1);
    const { lo, ticks: ys } = yRange(points);
    const sx = (v: number) => M.l + (v / xMax) * PW;
    const sy = (v: number) => M.t + (1 - (v - lo) / (1 - lo)) * PH;
    const xs = [0, 1, 2, 3, 4].map((i) => (xMax * i) / 4);
    const fx = tickFmt(xMax);

    // Labels sit beside the point; nudge them apart vertically so they never overlap.
    const placed = points
      .map((p, i) => ({ i, x: sx(p.usdPer100), y: sy(p.passRate) }))
      .sort((a, b) => a.y - b.y);
    const labelY = new Map<number, number>();
    let prev = -Infinity;
    for (const p of placed) {
      const y = Math.max(p.y, prev + LABEL_GAP);
      labelY.set(p.i, y);
      prev = y;
    }
    return { xMax, sx, sy, xs, ys, fx, lo, labelY };
  }, [points]);

  if (points.length === 0) return null;
  const a = active !== null ? points[active] : null;

  return (
    <figure className="chart">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="group"
        aria-label="Scatter chart of pass rate against cost per 100 queries, one point per configuration. A data table follows."
      >
        {/* gridlines and axes: recessive */}
        {geo.ys.map((v) => (
          <g key={`y${v}`}>
            <line x1={M.l} x2={W - M.r} y1={geo.sy(v)} y2={geo.sy(v)} className={v === geo.lo ? "axis" : "grid"} />
            <text x={M.l - 8} y={geo.sy(v) + 4} textAnchor="end" className="tick">
              {Math.round(v * 100)}%
            </text>
          </g>
        ))}
        {geo.xs.map((v, i) => (
          <g key={`x${i}`}>
            <line x1={geo.sx(v)} x2={geo.sx(v)} y1={M.t} y2={M.t + PH} className="grid" />
            <text x={geo.sx(v)} y={M.t + PH + 18} textAnchor="middle" className="tick">
              {geo.fx(v)}
            </text>
          </g>
        ))}
        <text x={M.l + PW / 2} y={H - 8} textAnchor="middle" className="axis-title">
          Cost: USD per 100 queries (further left is cheaper)
        </text>
        <text
          transform={`translate(14 ${M.t + PH / 2}) rotate(-90)`}
          textAnchor="middle"
          className="axis-title"
        >
          Cases passed (axis starts at {Math.round(geo.lo * 100)}%)
        </text>

        {points.map((p, i) => {
          const cx = geo.sx(p.usdPer100);
          const cy = geo.sy(p.passRate);
          const left = cx > M.l + PW * 0.7; // flip labels near the right edge
          const ly = geo.labelY.get(i) ?? cy;
          const isActive = active === i;
          return (
            <g
              key={p.name}
              tabIndex={0}
              role="img"
              aria-label={`${p.name}: ${(p.passRate * 100).toFixed(0)}% passed, $${fmtUsd(p.usdPer100)} per 100 queries`}
              onMouseEnter={() => setActive(i)}
              onMouseLeave={() => setActive(null)}
              onFocus={() => setActive(i)}
              onBlur={() => setActive(null)}
              className="pt"
            >
              {/* generous invisible hit target around the 10px marker */}
              <circle cx={cx} cy={cy} r={16} fill="transparent" />
              {(p.baseline || isActive) && <circle cx={cx} cy={cy} r={9} className="halo" />}
              <circle cx={cx} cy={cy} r={5} className="dot" />
              {ly !== cy && (
                <line x1={cx} y1={cy} x2={left ? cx - 8 : cx + 8} y2={ly - 4} className="leader" />
              )}
              <text
                x={left ? cx - 11 : cx + 11}
                y={ly + (ly !== cy ? 0 : 4)}
                textAnchor={left ? "end" : "start"}
                className={p.baseline ? "label strong" : "label"}
              >
                {p.name}
              </text>
              <title>{`${p.name}: ${(p.passRate * 100).toFixed(0)}% passed, $${fmtUsd(p.usdPer100)} per 100 queries`}</title>
            </g>
          );
        })}
      </svg>
      <figcaption className="muted small" aria-live="polite">
        {a
          ? `${a.name}: ${(a.passRate * 100).toFixed(0)}% passed at $${fmtUsd(a.usdPer100)} per 100 queries.`
          : "Hover or focus a point for exact values. The baseline has a ring."}
      </figcaption>
    </figure>
  );
}
