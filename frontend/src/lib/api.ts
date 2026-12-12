import { API_URL } from "./config";
import type {
  AgentRunBody,
  AgentRunResult,
  AgentStatusInfo,
  TeamRunBody,
  TeamRunResult,
  TeamStatusInfo,
} from "./agentTypes";
import type {
  ConversationData,
  DataReport,
  DocumentInfo,
  ImageEngineStatus,
  ImageGenerateBody,
  ImageJob,
  ImageJobList,
  MemoryInfo,
  MemoryKind,
  ProvidersResponse,
  TokenResponse,
  User,
  VisionOp,
  VisionResult,
} from "./types";

// Backend error format: {"error": {"code", "message", "details"}}
export class ApiError extends Error {
  status: number;
  code: string;
  details: unknown;

  constructor(status: number, code: string, message: string, details: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

async function toApiError(res: Response): Promise<ApiError> {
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
    // response was not JSON, keep the default message
  }
  return new ApiError(res.status, code, message, details);
}

// Sends the request and returns the raw Response. Throws ApiError for network
// problems and for every non-2xx answer.
async function send(
  path: string,
  init: RequestInit = {},
  token?: string,
): Promise<Response> {
  const headers = new Headers(init.headers);
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }

  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, { ...init, headers });
  } catch {
    throw new ApiError(
      0,
      "network_error",
      "Backend-ku connect aagala. Server run aagudha check pannu.",
      null,
    );
  }

  if (!res.ok) {
    throw await toApiError(res);
  }
  return res;
}

async function request<T>(
  path: string,
  init: RequestInit = {},
  token?: string,
): Promise<T> {
  const res = await send(path, init, token);
  // 204 No Content (for example DELETE) has no body to parse.
  if (res.status === 204) {
    return undefined as T;
  }
  return (await res.json()) as T;
}

// For endpoints that answer with a file (Phase 8: processed images).
async function requestBlob(
  path: string,
  init: RequestInit = {},
  token?: string,
): Promise<Blob> {
  const res = await send(path, init, token);
  return await res.blob();
}

export function registerUser(
  email: string,
  fullName: string,
  password: string,
): Promise<User> {
  return request<User>("/auth/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, full_name: fullName, password }),
  });
}

// Backend login uses OAuth2 form data: username = email.
export function loginUser(
  email: string,
  password: string,
): Promise<TokenResponse> {
  return request<TokenResponse>("/auth/login", {
    method: "POST",
    body: new URLSearchParams({ username: email, password }),
  });
}

export function fetchMe(token: string): Promise<User> {
  return request<User>("/users/me", {}, token);
}

export function fetchProviders(token: string): Promise<ProvidersResponse> {
  return request<ProvidersResponse>("/chat/providers", {}, token);
}

// Phase 6: documents
export function fetchDocuments(token: string): Promise<DocumentInfo[]> {
  return request<DocumentInfo[]>("/documents", {}, token);
}

// Do not set Content-Type here: the browser adds the multipart boundary itself.
export function uploadDocument(
  token: string,
  file: File,
): Promise<DocumentInfo> {
  const form = new FormData();
  form.append("file", file);
  return request<DocumentInfo>(
    "/documents",
    { method: "POST", body: form },
    token,
  );
}

export function deleteDocument(token: string, docId: string): Promise<void> {
  return request<void>(
    `/documents/${encodeURIComponent(docId)}`,
    { method: "DELETE" },
    token,
  );
}

// Phase 7: short-term conversation history
export function fetchConversation(
  token: string,
  conversationId: string,
): Promise<ConversationData> {
  return request<ConversationData>(
    `/conversations/${encodeURIComponent(conversationId)}/messages`,
    {},
    token,
  );
}

export function deleteConversation(
  token: string,
  conversationId: string,
): Promise<void> {
  return request<void>(
    `/conversations/${encodeURIComponent(conversationId)}`,
    { method: "DELETE" },
    token,
  );
}

// Phase 7: long-term memories
export function fetchMemories(token: string): Promise<MemoryInfo[]> {
  return request<MemoryInfo[]>("/memories", {}, token);
}

export function createMemory(
  token: string,
  content: string,
  kind: MemoryKind,
): Promise<MemoryInfo> {
  return request<MemoryInfo>(
    "/memories",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content, kind }),
    },
    token,
  );
}

export function deleteMemory(token: string, memoryId: number): Promise<void> {
  return request<void>(
    `/memories/${memoryId}`,
    { method: "DELETE" },
    token,
  );
}

// Phase 8: vision. conf is a number between 0.01 and 0.99 (optional).
export function detectObjects(
  token: string,
  file: File,
  conf?: number,
): Promise<VisionResult> {
  const form = new FormData();
  form.append("file", file);
  const query = conf === undefined ? "" : `?conf=${encodeURIComponent(String(conf))}`;
  return request<VisionResult>(
    `/vision/detect${query}`,
    { method: "POST", body: form },
    token,
  );
}

// Returns the processed image (PNG) as a Blob.
export function processImage(
  token: string,
  file: File,
  op: VisionOp,
  options: { width?: number; kernel?: number } = {},
): Promise<Blob> {
  const form = new FormData();
  form.append("file", file);
  const params = new URLSearchParams({ op });
  if (options.width !== undefined) params.set("width", String(options.width));
  if (options.kernel !== undefined) params.set("kernel", String(options.kernel));
  return requestBlob(
    `/vision/process?${params.toString()}`,
    { method: "POST", body: form },
    token,
  );
}

// Phase 9: image generation. The order returns at once (HTTP 202) with a job.
export function fetchImageStatus(token: string): Promise<ImageEngineStatus> {
  return request<ImageEngineStatus>("/images/status", {}, token);
}

export function generateImage(
  token: string,
  body: ImageGenerateBody,
): Promise<ImageJob> {
  return request<ImageJob>(
    "/images/generate",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    token,
  );
}

export function fetchImageJobs(token: string): Promise<ImageJobList> {
  return request<ImageJobList>("/images/jobs", {}, token);
}

export function cancelImageJob(token: string, jobId: string): Promise<ImageJob> {
  return request<ImageJob>(
    `/images/jobs/${encodeURIComponent(jobId)}/cancel`,
    { method: "POST" },
    token,
  );
}

export function deleteImageJob(token: string, jobId: string): Promise<void> {
  return request<void>(
    `/images/jobs/${encodeURIComponent(jobId)}`,
    { method: "DELETE" },
    token,
  );
}

// The PNG needs the login token, so it is fetched here and turned into a Blob.
export function fetchImageFile(token: string, jobId: string): Promise<Blob> {
  return requestBlob(
    `/images/jobs/${encodeURIComponent(jobId)}/file`,
    {},
    token,
  );
}

// Phase 11: data analysis. Do not set Content-Type: the browser adds the multipart boundary.
export function analyzeCsv(token: string, file: File): Promise<DataReport> {
  const form = new FormData();
  form.append("file", file);
  return request<DataReport>(
    "/analysis/csv",
    { method: "POST", body: form },
    token,
  );
}

// Phase 12: agents. The run endpoints answer only when the agent is finished
// (this can take a minute on a CPU laptop). Live steps come over the WebSocket.
export function fetchAgentStatus(token: string): Promise<AgentStatusInfo> {
  return request<AgentStatusInfo>("/agents/status", {}, token);
}

export function runAgent(
  token: string,
  body: AgentRunBody,
): Promise<AgentRunResult> {
  return request<AgentRunResult>(
    "/agents/run",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    token,
  );
}

export function fetchTeamStatus(token: string): Promise<TeamStatusInfo> {
  return request<TeamStatusInfo>("/team/status", {}, token);
}

export function runTeam(
  token: string,
  body: TeamRunBody,
): Promise<TeamRunResult> {
  return request<TeamRunResult>(
    "/team/run",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    token,
  );
}