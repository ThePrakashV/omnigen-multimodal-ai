import { ApiError } from "./api";
import { API_URL } from "./config";

// Phase 30: types and calls for /api/v1/workflows (same shapes as src/schemas/workflows.py)

export type NodeType = "input" | "output" | "template" | "condition" | "llm" | "agent" | "tool";
export type Port = "out" | "true" | "false";
export type ConfigValue = string | number | boolean;

export interface SpecNode {
  id: string;
  type: NodeType;
  label: string;
  position: { x: number; y: number };
  config: Record<string, ConfigValue>;
}

export interface SpecEdge {
  source: string;
  target: string;
  port: Port;
}

export interface WorkflowSpec {
  nodes: SpecNode[];
  edges: SpecEdge[];
}

export interface SavedWorkflow {
  id: number;
  name: string;
  description: string;
  spec: WorkflowSpec;
  updated_at: string;
}

export interface Problem {
  node_id: string | null;
  message: string;
}

export interface Run {
  id: string;
  workflow_id: number | null;
  status: "running" | "done" | "failed" | "cancelled";
  nodes: Record<string, { state: string; output: string }>;
  outputs: Record<string, string>;
  error: string;
  started_at: string;
  finished_at: string | null;
}

export interface Catalog {
  tools: { name: string; description: string }[];
  operators: string[];
  templates: { id: string; name: string; description: string; spec: WorkflowSpec }[];
  max_nodes: number;
  timeout_seconds: number;
}

async function call<T>(path: string, token: string, method = "GET", body?: unknown): Promise<T> {
  const headers = new Headers({ Authorization: `Bearer ${token}` });
  if (body !== undefined) headers.set("Content-Type", "application/json");

  let res: Response;
  try {
    res = await fetch(`${API_URL}/workflows${path}`, {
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
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const fetchCatalog = (token: string) => call<Catalog>("/catalog", token);
export const validateWorkflow = (token: string, spec: WorkflowSpec) =>
  call<{ valid: boolean; problems: Problem[] }>("/validate", token, "POST", { spec });

export const fetchWorkflows = (token: string) => call<SavedWorkflow[]>("", token);
export const saveWorkflow = (
  token: string,
  id: number | null,
  body: { name: string; description: string; spec: WorkflowSpec },
) => call<SavedWorkflow>(id === null ? "" : `/${id}`, token, id === null ? "POST" : "PUT", body);
export const deleteWorkflow = (token: string, id: number) =>
  call<void>(`/${id}`, token, "DELETE");

export const startRun = (
  token: string,
  body: { spec: WorkflowSpec; inputs: Record<string, string>; workflow_id: number | null },
) => call<Run>("/runs", token, "POST", body);
export const fetchRuns = (token: string) => call<Run[]>("/runs", token);
export const fetchRun = (token: string, id: string) =>
  call<Run>(`/runs/${encodeURIComponent(id)}`, token);
export const cancelRun = (token: string, id: string) =>
  call<Run>(`/runs/${encodeURIComponent(id)}/cancel`, token, "POST");