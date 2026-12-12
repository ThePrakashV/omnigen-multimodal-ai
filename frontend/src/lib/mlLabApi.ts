import { ApiError } from "./api";
import { API_URL } from "./config";
import type {
  DatasetMeta,
  JobResult,
  JobSummary,
  MlStatus,
  PreprocessSettings,
  PreviewResult,
  ProfileReport,
  RunDetail,
  RunSummary,
  TrainingSettings,
} from "./mlLabTypes";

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

function jsonBody(method: string, body: unknown, signal?: AbortSignal): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  };
}

const BASE = "/ml";

export function fetchMlStatus(token: string): Promise<MlStatus> {
  return call<MlStatus>(`${BASE}/status`, {}, token);
}

// ---- datasets
export async function listDatasets(token: string): Promise<DatasetMeta[]> {
  const body = await call<{ datasets: DatasetMeta[] }>(`${BASE}/datasets`, {}, token);
  return body.datasets;
}

export function uploadDataset(token: string, file: File): Promise<DatasetMeta> {
  const form = new FormData();
  form.append("file", file);
  // No Content-Type header: the browser adds the multipart boundary itself.
  return call<DatasetMeta>(`${BASE}/datasets`, { method: "POST", body: form }, token);
}

export function fetchProfile(token: string, datasetId: string): Promise<ProfileReport> {
  return call<ProfileReport>(`${BASE}/datasets/${datasetId}/profile`, {}, token);
}

export function deleteDataset(token: string, datasetId: string): Promise<void> {
  return callNoContent(`${BASE}/datasets/${datasetId}`, { method: "DELETE" }, token);
}

// ---- preprocessing and jobs
export function previewPreprocess(
  token: string,
  datasetId: string,
  preprocess: PreprocessSettings,
): Promise<PreviewResult> {
  return call<PreviewResult>(
    `${BASE}/preprocess/preview`,
    jsonBody("POST", { dataset_id: datasetId, preprocess }),
    token,
  );
}

export function submitJob(
  token: string,
  datasetId: string,
  preprocess: PreprocessSettings,
  training: TrainingSettings,
): Promise<JobSummary> {
  return call<JobSummary>(
    `${BASE}/jobs`,
    jsonBody("POST", { dataset_id: datasetId, preprocess, training }),
    token,
  );
}

export function fetchJob(token: string, jobId: string): Promise<JobSummary> {
  return call<JobSummary>(`${BASE}/jobs/${jobId}`, {}, token);
}

export function fetchJobResult(token: string, jobId: string): Promise<JobResult> {
  return call<JobResult>(`${BASE}/jobs/${jobId}/result`, {}, token);
}

export function cancelJob(token: string, jobId: string): Promise<JobSummary> {
  return call<JobSummary>(`${BASE}/jobs/${jobId}/cancel`, { method: "POST" }, token);
}

// ---- history (MLflow)
export async function listRuns(token: string, limit = 50): Promise<RunSummary[]> {
  const body = await call<{ runs: RunSummary[] }>(`${BASE}/runs?limit=${limit}`, {}, token);
  return body.runs;
}

export function fetchRun(token: string, runId: string): Promise<RunDetail> {
  return call<RunDetail>(`${BASE}/runs/${runId}`, {}, token);
}

export function deleteRun(token: string, runId: string): Promise<void> {
  return callNoContent(`${BASE}/runs/${runId}`, { method: "DELETE" }, token);
}