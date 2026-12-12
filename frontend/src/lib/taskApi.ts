import { ApiError } from "./api";
import { API_URL } from "./config";

// Phase 33: types and calls for /api/v1/tasks (same shapes as src/schemas/tasks.py)

export type StepKind = "tool" | "llm" | "agent" | "workflow";
export type CheckKind = "none" | "contains" | "not_contains" | "is_number";

export interface TaskStep {
  id: string;
  title: string;
  kind: StepKind;
  tool: string;
  workflow_id: number | null;
  input: string;
  depends_on: string[];
  check: { kind: CheckKind; value: string };
}

export interface StepState {
  state: "pending" | "waiting_approval" | "running" | "done" | "failed" | "skipped";
  output: string;
  input?: string;
  verdict: string;
  reason: string;
  attempts?: number;
  approval_id: string;
}

export interface Task {
  id: string;
  goal: string;
  status: "draft" | "running" | "done" | "failed" | "cancelled" | "interrupted";
  plan: { steps: TaskStep[] };
  steps: Record<string, StepState>;
  verified: boolean;
  error: string;
  created_at: string;
  finished_at: string | null;
}

export interface TaskCatalog {
  tools: { name: string; description: string; needs_approval: boolean }[];
  workflows: { id: number; name: string }[];
  max_steps: number;
}

async function call<T>(path: string, token: string, method = "GET", body?: unknown): Promise<T> {
  const headers = new Headers({ Authorization: `Bearer ${token}` });
  if (body !== undefined) headers.set("Content-Type", "application/json");

  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, {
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

const one = (id: string) => `/tasks/${encodeURIComponent(id)}`;

export const fetchTaskCatalog = (token: string) => call<TaskCatalog>("/tasks/catalog", token);
export const fetchTasks = (token: string) => call<Task[]>("/tasks", token);
export const createTask = (token: string, goal: string) =>
  call<Task>("/tasks", token, "POST", { goal });
export const savePlan = (token: string, id: string, steps: TaskStep[]) =>
  call<Task>(`${one(id)}/plan`, token, "PUT", { plan: { steps } });
export const generatePlan = (token: string, id: string) =>
  call<Task>(`${one(id)}/plan/generate`, token, "POST", {});
export const runTask = (token: string, id: string) =>
  call<Task>(`${one(id)}/run`, token, "POST", {});
export const cancelTask = (token: string, id: string) =>
  call<Task>(`${one(id)}/cancel`, token, "POST");
export const deleteTask = (token: string, id: string) => call<void>(one(id), token, "DELETE");
export const decideApproval = (token: string, id: string, approve: boolean) =>
  call<unknown>(
    `/security/approvals/${encodeURIComponent(id)}/${approve ? "approve" : "deny"}`,
    token,
    "POST",
  );