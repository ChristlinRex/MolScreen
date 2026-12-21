// Types mirror backend/app/schemas (Pydantic). Keep in sync when the API changes.

export interface Metric {
  name: string;
  value: number;
  threshold: number | null;
  operator: "<=" | ">=" | null;
  violated: boolean;
}

export interface CheckResult {
  check: string;
  passed: boolean | null;
  score: number | null;
  violation_count: number;
  metrics: Metric[];
  explanations: string[];
}

export interface StandardizationInfo {
  input_smiles: string;
  parent_smiles: string;
  notes: string[];
  warnings: string[];
}

export interface ErrorInfo {
  compound: string | null;
  stage: string;
  error_class: string;
  message: string;
  recovered: boolean;
}

export interface CompoundOutcome {
  mention: string;
  status: "ok" | "failed";
  name: string | null;
  cid: number | null;
  inchikey: string | null;
  resolved_via: string | null;
  repair_attempts: number;
  ambiguity_note: string | null;
  standardization: StandardizationInfo | null;
  checks: Record<string, CheckResult>;
  svg: string | null;
  errors: ErrorInfo[];
}

export interface RankEntry {
  rank: number;
  name: string;
  total_violations: number;
  qed: number | null;
  mw: number | null;
  basis: string;
}

export interface Synthesis {
  summary: string;
  tradeoffs: string[];
  recommendation: string;
  caveats: string[];
  source: "llm" | "template";
}

export interface NodeSpan {
  node: string;
  calls: number;
  latency_ms: number;
  llm_calls: number;
  input_tokens: number;
  output_tokens: number;
  usd: number;
}

export interface Telemetry {
  llm_calls: number;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  usd: number;
  latency_ms: number;
  pubchem_calls: number;
  models: string[];
  per_node: NodeSpan[];
}

export interface LLMTrace {
  model: string;
  effort: string;
  max_tokens: number;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  usd: number;
  stop_reason: string | null;
  system: string;
  user: string;
  response: string;
}

export interface TraceEvent {
  seq: number;
  t_ms: number;
  node: string;
  lane: "guardrail" | "llm" | "tool" | "code";
  status: "ok" | "info" | "warn" | "error";
  title: string;
  detail: string;
  compound: string | null;
  ms: number | null;
  data: Record<string, unknown>;
  llm: LLMTrace | null;
}

export interface ScreenResponse {
  request_id: string;
  status: "ok" | "partial" | "failed";
  message: string | null;
  plan: { checks: string[]; checks_rationale: string; rank: boolean } | null;
  compounds: CompoundOutcome[];
  ranking: RankEntry[];
  synthesis: Synthesis | null;
  errors: ErrorInfo[];
  telemetry: Telemetry;
  trace?: TraceEvent[];
}

export interface CaseDetail {
  id: string;
  category: string;
  query: string;
  expected: string[];
  passed: boolean;
  failed: { check: string; label: string; expected?: string; actual?: string }[];
  status: string;
  errors: string[];
  usd: number;
  llm_calls: number;
  repair_attempts: number;
  latency_ms: number;
}

export interface EvalConfigSummary {
  n: number;
  pass_rate: number;
  usd_per_100_queries: number;
  usd_per_passed_case: number | null;
  avg_llm_calls: number;
  avg_input_tokens: number;
  avg_output_tokens: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  resolution_accuracy: number | null;
  verdict_accuracy: number | null;
  check_precision: number | null;
  check_recall: number | null;
  repaired_cases: number;
  unrecovered_failures: Record<string, number>;
  recovered_failures: Record<string, number>;
  pass_by_category: Record<string, { passed: number; total: number }>;
  models: { planner: string; synthesis: string };
  cases?: CaseDetail[];
}

export type EvalsResponse =
  | { available: false }
  | {
      available: true;
      generated_at: string;
      prices_as_of: string;
      dataset_size: number;
      truncated: boolean;
      total_usd: number;
      configs: Record<string, EvalConfigSummary>;
      category_info?: Record<string, string>;
    };

export interface LiveStats {
  requests: number;
  total_usd: number;
  avg_usd: number;
  avg_latency_ms: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  avg_llm_calls: number;
  by_status: Record<string, number>;
  unrecovered_failures: Record<string, number>;
  recovered_failures: Record<string, number>;
  daily_budget_usd: number;
  spent_today_usd: number;
}

// Shipped in the bundle, so it must be a non-secret URL. Empty string = same origin.
const BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(
  path: string,
  password: string,
  init: RequestInit = {},
): Promise<{ status: number; body: T }> {
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", "X-API-Key": password, ...init.headers },
    });
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ApiError(0, "Could not reach the server. It may be starting up; try again in a moment.");
  }
  let body: unknown = null;
  try {
    body = await res.json();
  } catch {
    /* non-JSON error body */
  }
  if (res.ok) return { status: res.status, body: body as T };
  // A 503 for an exhausted budget still carries a structured ScreenResponse.
  if (res.status === 503 && body && typeof body === "object" && "request_id" in body) {
    return { status: res.status, body: body as T };
  }
  const detail =
    body && typeof body === "object" && "detail" in body && typeof (body as { detail: unknown }).detail === "string"
      ? (body as { detail: string }).detail
      : `Request failed (${res.status}).`;
  if (res.status === 429) throw new ApiError(429, "Too many requests. Wait a minute and try again.");
  throw new ApiError(res.status, detail);
}

export async function checkPassword(password: string): Promise<void> {
  await request<{ ok: boolean }>("/api/auth/check", password, { method: "POST" });
}

export async function screen(query: string, password: string, signal: AbortSignal): Promise<ScreenResponse> {
  const { body } = await request<ScreenResponse>("/api/screen", password, {
    method: "POST",
    body: JSON.stringify({ query }),
    signal,
  });
  return body;
}

export async function getEvals(password: string): Promise<EvalsResponse> {
  return (await request<EvalsResponse>("/api/audit/evals", password)).body;
}

export async function getLive(password: string): Promise<LiveStats> {
  return (await request<LiveStats>("/api/audit/live", password)).body;
}

// The password lives in sessionStorage only: gone when the tab closes, never in the bundle.
const KEY = "molscreen.pw";
export const session = {
  get: (): string => sessionStorage.getItem(KEY) ?? "",
  set: (pw: string): void => sessionStorage.setItem(KEY, pw),
  clear: (): void => sessionStorage.removeItem(KEY),
};
