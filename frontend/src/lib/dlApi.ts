import { ApiError } from "./api";
import { API_URL } from "./config";
import type {
  DlStatus,
  JobResult,
  JobSummary,
  ModelSettings,
  TrainingSettings,
} from "./dlTypes";

// Same error format as the rest of the app: {"error": {"code", "message", "details"}}
async function failure(res: Response): Promise<ApiError> {
  let code = "http_error";
  let message = `Request failed (HTTP ${res.status})`;
  let details: unknown = null;
  try {
    const body = await res.json();
    if (body && body.error) {
      code = body.error.code ?? code;
      message = body.error.message ?? message;
      details = body.error.details ?? null;
    } else if (res.status === 422) {
      message = "Request shape sari illa (HTTP 422). Fields check pannu.";
      details = body?.detail ?? null;
    }
  } catch {
    // not JSON, keep the default message
  }
  return new ApiError(res.status, code, message, details);
}

async function send(path: string, init: RequestInit, token: string): Promise<Response> {
  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${token}`);
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, { ...init, headers });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new ApiError(
      0,
      "network_error",
      "Backend-ku connect aagala. Server run aagudha check pannu.",
      null,
    );
  }
  if (!res.ok) {
    throw await failure(res);
  }
  return res;
}

async function call<T>(path: string, init: RequestInit, token: string): Promise<T> {
  const res = await send(path, init, token);
  return (await res.json()) as T;
}

// 204 No Content answers (deletes) have no body
async function callNoContent(path: string, init: RequestInit, token: string): Promise<void> {
  await send(path, init, token);
}

function jsonBody(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

const BASE = "/dl";

export function fetchDlStatus(token: string): Promise<DlStatus> {
  return call<DlStatus>(`${BASE}/status`, {}, token);
}

export async function listDlJobs(token: string): Promise<JobSummary[]> {
  const body = await call<{ jobs: JobSummary[] }>(`${BASE}/jobs`, {}, token);
  return body.jobs;
}

export function submitDlJob(
  token: string,
  model: ModelSettings,
  training: TrainingSettings,
): Promise<JobSummary> {
  return call<JobSummary>(`${BASE}/jobs`, jsonBody("POST", { model, training }), token);
}

export function fetchDlJob(token: string, jobId: string): Promise<JobSummary> {
  return call<JobSummary>(`${BASE}/jobs/${jobId}`, {}, token);
}

export function fetchDlResult(token: string, jobId: string): Promise<JobResult> {
  return call<JobResult>(`${BASE}/jobs/${jobId}/result`, {}, token);
}

export function cancelDlJob(token: string, jobId: string): Promise<JobSummary> {
  return call<JobSummary>(`${BASE}/jobs/${jobId}/cancel`, { method: "POST" }, token);
}

export function deleteDlJob(token: string, jobId: string): Promise<void> {
  return callNoContent(`${BASE}/jobs/${jobId}`, { method: "DELETE" }, token);
}