import { ApiError } from "./api";
import { API_URL } from "./config";
import type {
  BayesCompareResult,
  BayesQueryResult,
  BeliefResult,
  CausalResult,
  DiscoverResult,
  GenerateResult,
  HypothesesResult,
  IntervalResult,
  NeuroStatus,
  ProbDecideResult,
  RulesConfResult,
  SolveBody,
  SolveResult,
  UtilityResult,
} from "./neurosymTypes";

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

const BASE = "/neurosym";

export function fetchNeuroStatus(token: string): Promise<NeuroStatus> {
  return call<NeuroStatus>(`${BASE}/status`, {}, token);
}

export function runCausal(token: string, body: unknown): Promise<CausalResult> {
  return post<CausalResult>(token, `${BASE}/causal/analyze`, body);
}

export function runBayesQuery(token: string, body: unknown): Promise<BayesQueryResult> {
  return post<BayesQueryResult>(token, `${BASE}/bayes/query`, body);
}

export function runBayesCompare(token: string, body: unknown): Promise<BayesCompareResult> {
  return post<BayesCompareResult>(token, `${BASE}/bayes/compare`, body);
}

export function runBootstrap(token: string, body: unknown): Promise<IntervalResult> {
  return post<IntervalResult>(token, `${BASE}/uncertainty/bootstrap`, body);
}

export function runRate(token: string, body: unknown): Promise<IntervalResult> {
  return post<IntervalResult>(token, `${BASE}/uncertainty/rate`, body);
}

export function runBelief(token: string, body: unknown): Promise<BeliefResult> {
  return post<BeliefResult>(token, `${BASE}/evidence/update`, body);
}

export function runUtility(token: string, body: unknown): Promise<UtilityResult> {
  return post<UtilityResult>(token, `${BASE}/evidence/decide`, body);
}

export function runDiscover(token: string, body: unknown): Promise<DiscoverResult> {
  return post<DiscoverResult>(token, `${BASE}/discover`, body);
}

export function runHypotheses(token: string, body: unknown): Promise<HypothesesResult> {
  return post<HypothesesResult>(token, `${BASE}/hypotheses/evaluate`, body);
}

// The model proposes the hypotheses, so this can take a minute on a CPU laptop.
export function runGenerate(
  token: string,
  body: unknown,
  signal?: AbortSignal,
): Promise<GenerateResult> {
  return post<GenerateResult>(token, `${BASE}/hypotheses/generate`, body, signal);
}

export function runRulesConfidence(token: string, body: unknown): Promise<RulesConfResult> {
  return post<RulesConfResult>(token, `${BASE}/bridge/rules-confidence`, body);
}

export function runProbDecide(token: string, body: unknown): Promise<ProbDecideResult> {
  return post<ProbDecideResult>(token, `${BASE}/bridge/decide`, body);
}

// The model structures the question, so this can take a minute on a CPU laptop.
export function solveNeuro(
  token: string,
  body: SolveBody,
  signal?: AbortSignal,
): Promise<SolveResult> {
  return post<SolveResult>(token, `${BASE}/solve`, body, signal);
}