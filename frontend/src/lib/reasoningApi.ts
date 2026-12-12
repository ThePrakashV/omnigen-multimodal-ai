import { ApiError } from "./api";
import { API_URL } from "./config";
import type {
  DecideResult,
  PlanResult,
  ReasoningStatusInfo,
  RulesResult,
  ScheduleResult,
  SolveBody,
  SolveResponse,
} from "./reasoningTypes";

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
      message = "Request shape sari illa (HTTP 422). JSON fields check pannu.";
      details = body?.detail ?? null;
    }
  } catch {
    // not JSON, keep the default message
  }
  return new ApiError(res.status, code, message, details);
}

async function call<T>(
  path: string,
  init: RequestInit,
  token: string,
): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${token}`);

  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, { ...init, headers });
  } catch (err) {
    // A cancelled request (user pressed Stop) must stay an AbortError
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
  return (await res.json()) as T;
}

function post<T>(
  token: string,
  path: string,
  body: unknown,
  signal?: AbortSignal,
): Promise<T> {
  return call<T>(
    path,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    },
    token,
  );
}

export function fetchReasoningStatus(token: string): Promise<ReasoningStatusInfo> {
  return call<ReasoningStatusInfo>("/reasoning/status", {}, token);
}

export function runRules(token: string, body: unknown): Promise<RulesResult> {
  return post<RulesResult>(token, "/reasoning/rules/run", body);
}

export function runPlan(token: string, body: unknown): Promise<PlanResult> {
  return post<PlanResult>(token, "/reasoning/plan", body);
}

export function runSchedule(token: string, body: unknown): Promise<ScheduleResult> {
  return post<ScheduleResult>(token, "/reasoning/schedule", body);
}

export function runDecide(token: string, body: unknown): Promise<DecideResult> {
  return post<DecideResult>(token, "/reasoning/decide", body);
}

// The model structures the question, so this can take a minute on a CPU laptop.
export function solveQuestion(
  token: string,
  body: SolveBody,
  signal?: AbortSignal,
): Promise<SolveResponse> {
  return post<SolveResponse>(token, "/reasoning/solve", body, signal);
}