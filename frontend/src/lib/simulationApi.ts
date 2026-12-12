import { ApiError } from "./api";
import { API_URL } from "./config";

// Phase 35: types and calls for /api/v1/simulations (same shapes as src/schemas/simulation.py)

export type Kind = "gridworld" | "bandit" | "queue" | "agent";

export interface Expectation {
  metric: string;
  op: ">=" | "<=";
  value: number;
}

export interface Experiment {
  name: string;
  scenario: { kind: Kind } & Record<string, unknown>;
  seed: number;
  repeats: number;
  limits: {
    max_seconds: number;
    max_cpu_seconds: number;
    max_steps: number;
    max_memory_mb: number;
  };
  expect: Expectation[];
}

export interface Stat {
  median: number;
  min: number;
  max: number;
}

export interface SimulationResult {
  note: string;
  summary: Record<string, Stat>;
  series: { label: string; points: number[] };
  checks: (Expectation & { actual: number; passed: boolean })[];
  fingerprint: string;
}

export interface Simulation {
  id: string;
  status: "running" | "done" | "failed" | "stopped" | "cancelled";
  config: Experiment;
  // Empty unless the run is done
  result: Partial<SimulationResult>;
  error: string;
  created_at: string;
}

export interface SimulationCatalog {
  note: string;
  metrics: Record<Kind, string[]>;
}

async function call<T>(path: string, token: string, method = "GET", body?: unknown): Promise<T> {
  const headers = new Headers({ Authorization: `Bearer ${token}` });
  if (body !== undefined) headers.set("Content-Type", "application/json");

  let res: Response;
  try {
    res = await fetch(`${API_URL}/simulations${path}`, {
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

const one = (id: string) => `/${encodeURIComponent(id)}`;

export const fetchSimulationCatalog = (token: string) =>
  call<SimulationCatalog>("/catalog", token);
export const fetchSimulations = (token: string) => call<Simulation[]>("", token);
export const startSimulation = (token: string, experiment: Experiment) =>
  call<Simulation>("", token, "POST", { experiment });
export const rerunSimulation = (token: string, id: string) =>
  call<Simulation>(`${one(id)}/rerun`, token, "POST");
export const cancelSimulation = (token: string, id: string) =>
  call<Simulation>(`${one(id)}/cancel`, token, "POST");
export const deleteSimulation = (token: string, id: string) =>
  call<void>(one(id), token, "DELETE");
export const exportToMlLab = (token: string, id: string) =>
  call<{ dataset_id: string; name: string }>(`${one(id)}/export-ml`, token, "POST");
export const exportToMlflow = (token: string, id: string) =>
  call<void>(`${one(id)}/export-mlflow`, token, "POST");