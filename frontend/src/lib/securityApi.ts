import { ApiError } from "./api";
import { API_URL } from "./config";

// Phase 26E: types and calls for /api/v1/security (same shapes as src/schemas/security.py)

export interface Approval {
  id: string;
  tool: string;
  preview: string;
  status: string;
  seconds_left: number;
}

export interface SecurityStatus {
  mode: string;
  max_total_chars: number;
  chat_rate_max: number;
  chat_rate_window_seconds: number;
  approval_timeout_seconds: number;
  approval_max_pending: number;
  pending_approvals: number;
}

export interface SecurityEvent {
  id: number;
  user_id: number | null;
  kind: string;
  action: string;
  detail: string;
  created_at: string;
}

export interface EventList {
  items: SecurityEvent[];
  total: number;
}

export interface AuditRow {
  id: number;
  user_id: number | null;
  action: string;
  target: string;
  detail: string;
  created_at: string;
}

export interface VoiceStatus {
  consent: boolean;
  enrolled: boolean;
  sample_count: number;
  backend: string | null;
  min_samples: number;
  max_samples: number;
  threshold: number;
  experimental: boolean;
}

export interface VoiceVerifyResult {
  score: number;
  match: boolean;
  threshold: number;
  experimental: boolean;
}

export const VOICE_PURPOSE_FALLBACK = "voice_biometrics";

async function call<T>(path: string, token: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${token}`);

  let res: Response;
  try {
    res = await fetch(`${API_URL}/security${path}`, { ...init, headers, cache: "no-store" });
  } catch {
    throw new ApiError(
      0,
      "network_error",
      "Backend-ku connect aagala. Server run aagudha check pannu.",
      null,
    );
  }

  if (!res.ok) {
    let code = "http_error";
    let message = `Request failed (HTTP ${res.status})`;
    let details: unknown = null;
    try {
      const body = await res.json();
      if (body && body.error) {
        code = body.error.code ?? code;
        message = body.error.message ?? message;
        details = body.error.details ?? null;
      }
    } catch {
      // not JSON, keep the default message
    }
    throw new ApiError(res.status, code, message, details);
  }
  return (await res.json()) as T;
}

export const fetchSecurityStatus = (token: string) =>
  call<SecurityStatus>("/status", token);

export const fetchApprovals = (token: string) =>
  call<{ items: Approval[] }>("/approvals", token);

export const decideApproval = (token: string, id: string, approve: boolean) =>
  call<Approval>(
    `/approvals/${encodeURIComponent(id)}/${approve ? "approve" : "deny"}`,
    token,
    { method: "POST" },
  );

export const fetchEvents = (token: string, limit: number, offset: number) =>
  call<EventList>(`/events?limit=${limit}&offset=${offset}`, token);

export const fetchAudit = (token: string) =>
  call<{ items: AuditRow[] }>("/audit?limit=50", token);

export const fetchAdminEvents = (token: string) =>
  call<EventList>("/admin/events?limit=50", token);

export const fetchAdminAudit = (token: string) =>
  call<{ items: AuditRow[] }>("/admin/audit?limit=50", token);

export const fetchConsents = (token: string) =>
  call<{ purposes: Record<string, boolean> }>("/consents", token);

export const setConsent = (token: string, purpose: string, granted: boolean) =>
  call<{ purposes: Record<string, boolean> }>(
    `/consents/${encodeURIComponent(purpose)}`,
    token,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ granted }),
    },
  );

export const exportMyData = (token: string) =>
  call<Record<string, unknown>>("/privacy/export", token);

export const deleteMyData = (token: string) =>
  call<{
    events: number;
    consents: number;
    facts: number;
    tasks: number;
    models: number;
    workflows: number;
    task_runs: number;
    simulations: number;
    workspaces: number;
  }>("/privacy/data", token, { method: "DELETE" });

export const fetchVoiceStatus = (token: string) =>
  call<VoiceStatus>("/voice/status", token);

// Do not set Content-Type: the browser adds the multipart boundary itself.
export function enrollVoice(token: string, recordings: Blob[]) {
  const form = new FormData();
  recordings.forEach((blob, i) => form.append("files", blob, `sample${i + 1}.wav`));
  return call<VoiceStatus>("/voice/enroll", token, { method: "POST", body: form });
}

export function verifyVoice(token: string, recording: Blob) {
  const form = new FormData();
  form.append("file", recording, "verify.wav");
  return call<VoiceVerifyResult>("/voice/verify", token, { method: "POST", body: form });
}

export const deleteVoiceProfile = (token: string) =>
  call<{ deleted: boolean }>("/voice/profile", token, { method: "DELETE" });