import { ApiError } from "./api";
import { API_URL } from "./config";

// Phase 34: types and calls for /api/v1/models (same shapes as src/schemas/model_registry.py)

export const STAGES = ["none", "staging", "production", "archived"] as const;
export type Stage = (typeof STAGES)[number];
export type FileKind = "weights" | "onnx" | "meta";

export interface ModelVersion {
  version: number;
  stage: Stage;
  job_id: string;
  arch: string;
  dataset: string;
  metrics: Record<string, number>;
  onnx_passed: boolean;
  files: Record<FileKind, number | null>;
  onnx_sha256: string | null;
  note: string;
  created_at: string;
  stage_changed_at: string | null;
}

export interface RegisteredModel {
  id: number;
  name: string;
  description: string;
  created_at: string;
  updated_at: string;
  versions: ModelVersion[];
}

export interface ExportOption {
  job_id: string;
  created_at: number;
  arch: string;
  dataset: string;
  metrics: Record<string, number>;
  onnx_passed: boolean;
}

export interface RegisterBody {
  job_id: string;
  name: string;
  description: string;
  note: string;
}

async function send(path: string, token: string, method = "GET", body?: unknown): Promise<Response> {
  const headers = new Headers({ Authorization: `Bearer ${token}` });
  if (body !== undefined) headers.set("Content-Type", "application/json");

  let res: Response;
  try {
    res = await fetch(`${API_URL}/models${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: "no-store",
    });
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
      const data = await res.json();
      if (data && data.error) {
        code = data.error.code ?? code;
        message = data.error.message ?? message;
        details = data.error.details ?? null;
      }
    } catch {
      // not JSON, keep the default message
    }
    throw new ApiError(res.status, code, message, details);
  }
  return res;
}

async function call<T>(path: string, token: string, method = "GET", body?: unknown): Promise<T> {
  const res = await send(path, token, method, body);
  // DELETE answers 204 with no body
  return (res.status === 204 ? undefined : await res.json()) as T;
}

export const fetchModels = (token: string) => call<RegisteredModel[]>("", token);

export const fetchExportOptions = (token: string) => call<ExportOption[]>("/exports", token);

export const registerModel = (token: string, body: RegisterBody) =>
  call<RegisteredModel>("/register", token, "POST", body);

export const setStage = (token: string, modelId: number, version: number, stage: Stage) =>
  call<RegisteredModel>(`/${modelId}/versions/${version}`, token, "PATCH", { stage });

export const verifyVersion = (token: string, modelId: number, version: number) =>
  call<{ ok: boolean; files: Record<string, boolean> }>(
    `/${modelId}/versions/${version}/verify`,
    token,
    "POST",
  );

export const deleteVersion = (token: string, modelId: number, version: number) =>
  call<void>(`/${modelId}/versions/${version}`, token, "DELETE");

export const deleteModel = (token: string, modelId: number) =>
  call<void>(`/${modelId}`, token, "DELETE");

// The download needs the login header, so it cannot be a plain link
export async function downloadFile(
  token: string,
  modelId: number,
  version: number,
  kind: FileKind,
): Promise<void> {
  const res = await send(`/${modelId}/versions/${version}/files/${kind}`, token);
  const url = URL.createObjectURL(await res.blob());
  const link = document.createElement("a");
  link.href = url;
  const extension = { weights: "pt", onnx: "onnx", meta: "json" }[kind];
  link.download = `omnigen-model${modelId}-v${version}.${extension}`;
  link.click();
  URL.revokeObjectURL(url);
}