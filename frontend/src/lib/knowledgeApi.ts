import { ApiError } from "./api";
import { API_URL } from "./config";

// Phase 32E: types and calls for /api/v1/knowledge (same shapes as src/schemas/knowledge.py)

export type FactStatus = "pending" | "approved" | "rejected" | "superseded";

export interface SourceRef {
  source_type: "memory" | "document";
  source_id: string;
  snippet: string;
}

export interface Fact {
  id: number;
  subject: string;
  subject_type: string;
  predicate: string;
  object: string;
  object_type: string;
  status: FactStatus;
  created_at: string;
  sources: SourceRef[];
}

export interface FactList {
  items: Fact[];
  total: number;
}

export interface Entity {
  id: number;
  name: string;
  type: string;
}

export interface GraphView {
  center: Entity;
  nodes: Entity[];
  edges: Fact[];
  truncated: boolean;
}

export interface Conflict {
  subject: string;
  predicate: string;
  facts: Fact[];
}

export interface JobStatus {
  status: "idle" | "running" | "finished" | "failed";
  source_type: "memory" | "document" | null;
  source_id: string | null;
  total: number;
  done: number;
  added: number;
  skipped: number;
  failed: number;
  next_offset: number | null;
  message: string;
}

export interface FactChanges {
  subject?: string;
  predicate?: string;
  object?: string;
}

export const PREDICATES = [
  "lives_in",
  "born_in",
  "works_at",
  "studies_at",
  "role_is",
  "works_on",
  "uses",
  "has_skill",
  "likes",
  "knows",
  "part_of",
  "located_in",
  "created",
  "related_to",
];

// The entity "user" is the owner of the notes
export const displayName = (name: string) => (name === "user" ? "You" : name);

async function call<T>(path: string, token: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${token}`);
  if (init.body) headers.set("Content-Type", "application/json");

  let res: Response;
  try {
    res = await fetch(`${API_URL}/knowledge${path}`, { ...init, headers, cache: "no-store" });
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
      const body = await res.json();
      if (body && body.error) {
        code = body.error.code ?? code;
        message = body.error.message ?? message;
        details = body.error.details ?? null;
      }
    } catch {
      // not JSON, keep the default message
    }
    throw new ApiError(res.status, code, message, details);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const startExtraction = (
  token: string,
  sourceType: "memory" | "document",
  sourceId: string | null,
  offset: number,
) =>
  call<JobStatus>("/extract", token, {
    method: "POST",
    body: JSON.stringify({ source_type: sourceType, source_id: sourceId, offset }),
  });

export const fetchExtractStatus = (token: string) =>
  call<JobStatus>("/extract/status", token);

export const fetchFacts = (token: string, status: FactStatus, limit: number, offset: number) =>
  call<FactList>(`/facts?status=${status}&limit=${limit}&offset=${offset}`, token);

export const decideFact = (token: string, id: number, decision: "approve" | "reject") =>
  call<Fact>(`/facts/${id}/${decision}`, token, { method: "POST" });

export const correctFact = (token: string, id: number, changes: FactChanges) =>
  call<Fact>(`/facts/${id}`, token, { method: "PATCH", body: JSON.stringify(changes) });

export const deleteFact = (token: string, id: number) =>
  call<void>(`/facts/${id}`, token, { method: "DELETE" });

export const fetchConflicts = (token: string) =>
  call<{ items: Conflict[] }>("/conflicts", token);

export const keepFact = (token: string, id: number) =>
  call<unknown>(`/facts/${id}/keep`, token, { method: "POST" });

export const searchEntities = (token: string, q: string) =>
  call<{ items: Entity[] }>(`/search?q=${encodeURIComponent(q)}&limit=20`, token);

export const fetchGraph = (token: string, entityId: number, depth: number) =>
  call<GraphView>(`/entities/${entityId}/graph?depth=${depth}`, token);