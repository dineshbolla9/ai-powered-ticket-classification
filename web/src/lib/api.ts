// Thin client for the FastAPI service. Every unsafe request carries the CSRF header the API requires.

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

function describe(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail))
    return detail
      .map((d: { loc?: unknown[]; msg?: string }) => {
        const field = (d.loc ?? []).filter((p) => p !== "body").join(".");
        return field ? `${field}: ${d.msg}` : d.msg ?? "";
      })
      .join("; ");
  if (detail && typeof detail === "object" && "reason" in detail) return String((detail as { reason: unknown }).reason);
  return "Request failed";
}

const FRIENDLY: Record<string, string> = {
  LOGIN_BAD_CREDENTIALS: "Email or password is incorrect, or the email address has not been verified yet.",
  LOGIN_USER_NOT_VERIFIED: "Verify your email address before signing in.",
  REGISTER_USER_ALREADY_EXISTS: "An account with this email address already exists.",
  VERIFY_USER_BAD_TOKEN: "This verification link is invalid or has expired.",
  VERIFY_USER_ALREADY_VERIFIED: "This email address is already verified. You can sign in.",
  RESET_PASSWORD_BAD_TOKEN: "This reset link is invalid, expired or already used.",
};

export async function api<T = unknown>(path: string, init: RequestInit & { json?: unknown } = {}): Promise<T> {
  const { json, headers, ...rest } = init;
  const h = new Headers(headers);
  h.set("X-CSRF-Protection", "1");
  let body = rest.body;
  if (json !== undefined) {
    h.set("Content-Type", "application/json");
    body = JSON.stringify(json);
  }
  const res = await fetch(path, { credentials: "same-origin", ...rest, headers: h, body });
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`;
    try {
      const data = await res.json();
      const text = describe(data.detail);
      message = FRIENDLY[text] ?? text;
    } catch {
      /* not JSON */
    }
    if (res.status === 429) message = "Too many attempts. Please wait a minute and try again.";
    throw new ApiError(res.status, message);
  }
  if (res.status === 204) return undefined as T;
  const type = res.headers.get("content-type") ?? "";
  return (type.includes("json") ? res.json() : res.text()) as Promise<T>;
}

export function qs(params: Record<string, string | string[] | undefined | null>): string {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v == null || v === "") continue;
    for (const item of Array.isArray(v) ? v : [v]) p.append(k, item);
  }
  const s = p.toString();
  return s ? `?${s}` : "";
}

export type Role = "owner" | "admin" | "analyst" | "viewer";
export const ROLE_RANK: Record<Role, number> = { viewer: 0, analyst: 1, admin: 2, owner: 3 };
export const atLeast = (role: Role | undefined, min: Role) => role != null && ROLE_RANK[role] >= ROLE_RANK[min];

export interface Me { id: string; email: string; full_name: string; is_verified: boolean }
export interface Org { id: string; name: string; plan: string; role: Role; created_at: string }
export interface ModelSummary {
  id: string; version: string | null; status: "training" | "ready" | "failed"; created_at: string; finished_at: string | null;
  activated_at: string | null; error: string | null; is_active: boolean; rows_used: number | null;
  queue_f1_macro: number | null; priority_f1_macro: number | null; beats_baseline: Record<string, boolean> | null;
}
export interface Workspace {
  id: string; name: string; queue_target_accuracy: number; priority_target_accuracy: number; retention_days: number | null;
  created_at: string; active_model: ModelSummary | null;
}
export type Field = "external_id" | "subject" | "body" | "queue" | "priority";
export interface Dataset {
  id: string; kind: "labelled" | "batch"; filename: string; sha256: string; size_bytes: number; columns: string[]; rows_read: number;
  mapping: Partial<Record<Field, string>> | null; mapping_confirmed: boolean; status: string; detail: string | null; created_at: string;
  original_deleted_at: string | null;
}
export interface Preview {
  rows: Record<string, string | number>[]; rows_total: number; empty_text_rows: number | null;
  label_counts: Partial<Record<"queue" | "priority", Record<string, number>>>;
}
export interface Evidence { term: string; contribution: number }
export type TicketStatus = "unclassified" | "needs_review" | "suggested" | "confirmed";
export interface Ticket {
  id: string; external_id: string | null; subject: string; body: string; source: string; created_at: string; status: TicketStatus;
  model_version: string | null; predicted_queue: string | null; queue_confidence: number | null; predicted_priority: string | null;
  priority_confidence: number | null; review_reasons: string[]; evidence: { queue: Evidence[]; priority: Evidence[] } | null;
  final_queue: string | null; final_priority: string | null; corrected: boolean | null; reviewed_at: string | null;
}
export interface Similar { id: string; subject: string; status: TicketStatus; queue: string | null; priority: string | null; similarity: number }
export interface Job {
  id: string; kind: string; status: string; dataset_id: string | null; model_id: string | null; detail: Record<string, unknown> | null;
  error: string | null; created_at: string; started_at: string | null; finished_at: string | null;
}
export interface Metrics { accuracy: number; precision_macro: number; recall_macro: number; f1_macro: number; f1_weighted: number }
export interface TargetReport {
  model: string; params: Record<string, unknown>; classes: string[]; class_counts_train: Record<string, number>;
  validation: Metrics; test: Metrics; baseline_majority_test: Metrics; beats_baseline: boolean;
  per_class_test: { class: string; precision: number; recall: number; f1: number; support: number }[];
  confusion_matrix_test: { labels: string[]; matrix: number[][] }; calibration_ece_test: number; review_threshold: number;
  target_accuracy: number; always_review: boolean; test_share_without_review: number; test_accuracy_without_review: number | null;
  latency: { single_ms_p50: number; single_ms_p95: number; batch_tickets_per_s: number };
}
export interface ModelReport {
  version: string; trained_at: string;
  data: Record<string, unknown> & { rows_in: number; rows_used: number; split_sizes: Record<string, number>; excluded_rare_classes: Record<string, Record<string, number>> };
  targets: { queue: TargetReport; priority: TargetReport };
  sources: { datasets: { filename: string; rows: number }[]; confirmed_tickets: number };
}
export const STATUS_LABEL: Record<TicketStatus, string> = {
  unclassified: "Not classified", needs_review: "Needs review", suggested: "Suggested", confirmed: "Confirmed",
};
