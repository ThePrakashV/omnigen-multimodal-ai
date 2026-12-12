import { ApiError } from "./api";
import { API_URL } from "./config";

// Phase 31: types and calls for /api/v1/collab (same shapes as src/schemas/collab.py)

export type CollabMode = "review" | "compare";

export interface AvailableModel {
  provider: string;
  model: string;
  local: boolean;
}

export interface CollabStatus {
  models: AvailableModel[];
  ollama_reachable: boolean;
  max_compare: number;
  timeout_seconds: number;
}

export interface CollabStep {
  role: "draft" | "critique" | "final" | "answer";
  provider: string;
  model: string;
  text: string;
  error: string | null;
  elapsed_ms: number;
}

export interface CollabResult {
  run_id: string;
  mode: CollabMode;
  status: "ok" | "partial";
  answer: string | null;
  steps: CollabStep[];
  elapsed_ms: number;
}

export interface CollabBody {
  question: string;
  mode: CollabMode;
  participants: { provider: string; model: string }[];
}

async function call<T>(path: string, token: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${token}`);
  if (init.body) headers.set("Content-Type", "application/json");

  let res: Response;
  try {
    res = await fetch(`${API_URL}/collab${path}`, { ...init, headers, cache: "no-store" });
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

export const fetchCollabStatus = (token: string) => call<CollabStatus>("/status", token);

export const runCollab = (token: string, body: CollabBody) =>
  call<CollabResult>("/run", token, { method: "POST", body: JSON.stringify(body) });