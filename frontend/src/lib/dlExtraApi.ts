import { ApiError } from "./api";
import { API_URL } from "./config";
import type { JobSummary } from "./dlTypes";
import type {
  AttentionReport,
  Comparison,
  ExportInfo,
  ExportKind,
  MlLabJobBody,
  PretrainedBenchmark,
  PretrainedInspect,
  PretrainedModel,
  RunDetail,
  RunSummary,
} from "./dlExtraTypes";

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

function jsonBody(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

const BASE = "/dl";

// ------------------------------------------------------------------ history
export async function listDlRuns(token: string, limit = 50): Promise<RunSummary[]> {
  const body = await call<{ runs: RunSummary[] }>(`${BASE}/runs?limit=${limit}`, {}, token);
  return body.runs;
}

export function fetchDlRun(token: string, runId: string): Promise<RunDetail> {
  return call<RunDetail>(`${BASE}/runs/${runId}`, {}, token);
}

export async function deleteDlRun(token: string, runId: string): Promise<void> {
  await send(`${BASE}/runs/${runId}`, { method: "DELETE" }, token);
}

// ------------------------------------------------------------------- export
export function createExport(token: string, jobId: string): Promise<ExportInfo> {
  return call<ExportInfo>(`${BASE}/jobs/${jobId}/export`, { method: "POST" }, token);
}

// null when this job has no export yet (the backend answers 404)
export async function fetchExport(token: string, jobId: string): Promise<ExportInfo | null> {
  try {
    return await call<ExportInfo>(`${BASE}/jobs/${jobId}/export`, {}, token);
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) {
      return null;
    }
    throw err;
  }
}

export async function deleteExport(token: string, jobId: string): Promise<void> {
  await send(`${BASE}/jobs/${jobId}/export`, { method: "DELETE" }, token);
}

// The file needs the Authorization header, so it is fetched as a Blob (a plain link would not work).
export async function downloadExport(token: string, jobId: string, kind: ExportKind): Promise<Blob> {
  const res = await send(`${BASE}/jobs/${jobId}/export/${kind}`, {}, token);
  return await res.blob();
}

// ---------------------------------------------------------------- attention
export function fetchAttention(token: string, jobId: string, samples: number): Promise<AttentionReport> {
  return call<AttentionReport>(`${BASE}/jobs/${jobId}/attention?samples=${samples}`, {}, token);
}

// ---------------------------------------------------------------- pretrained
export async function listPretrained(token: string): Promise<PretrainedModel[]> {
  const body = await call<{ models: PretrainedModel[] }>(`${BASE}/pretrained`, {}, token);
  return body.models;
}

export function inspectPretrained(token: string, name: string): Promise<PretrainedInspect> {
  return call<PretrainedInspect>(`${BASE}/pretrained/${encodeURIComponent(name)}`, {}, token);
}

export function benchmarkPretrained(token: string, name: string, runs: number): Promise<PretrainedBenchmark> {
  return call<PretrainedBenchmark>(
    `${BASE}/pretrained/${encodeURIComponent(name)}/benchmark?runs=${runs}`,
    { method: "POST" },
    token,
  );
}

// ------------------------------------------------------------ ML Lab bridge
export function submitMlLabJob(token: string, body: MlLabJobBody): Promise<JobSummary> {
  return call<JobSummary>(`${BASE}/bridge/ml-lab/jobs`, jsonBody("POST", body), token);
}

export function compareJob(token: string, jobId: string, algorithms: string[]): Promise<Comparison> {
  return call<Comparison>(
    `${BASE}/bridge/ml-lab/jobs/${jobId}/compare`,
    jsonBody("POST", { algorithms }),
    token,
  );
}