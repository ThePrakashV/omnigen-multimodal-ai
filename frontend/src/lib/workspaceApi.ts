import { ApiError } from "./api";
import { API_URL } from "./config";

// Phase 36: types and calls for /api/v1/workspaces (same shapes as src/schemas/workspaces.py)

export type Role = "owner" | "editor" | "viewer";
export type ItemKind = "note" | "rules" | "workflow";

export interface Workspace {
  id: number;
  name: string;
  role: Role;
  created_at: string;
}

export interface Member {
  user_id: number;
  email: string;
  full_name: string;
  role: Role;
}

export interface Item {
  id: number;
  kind: ItemKind;
  title: string;
  text: string;
  version: number;
  author_id: number;
  author: string;
  updated_at: string;
}

export interface Activity {
  id: number;
  user: string;
  action: string;
  detail: string;
  created_at: string;
}

export interface WorkspaceDetail extends Workspace {
  members: Member[];
  items: Item[];
  activity: Activity[];
}

async function call<T>(path: string, token: string, method = "GET", body?: unknown): Promise<T> {
  const headers = new Headers({ Authorization: `Bearer ${token}` });
  if (body !== undefined) headers.set("Content-Type", "application/json");

  let res: Response;
  try {
    res = await fetch(`${API_URL}/workspaces${path}`, {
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
  return (res.status === 204 ? undefined : await res.json()) as T;
}

export const fetchWorkspaces = (token: string) => call<Workspace[]>("", token);
export const createWorkspace = (token: string, name: string) =>
  call<Workspace>("", token, "POST", { name });
export const fetchWorkspace = (token: string, id: number) =>
  call<WorkspaceDetail>(`/${id}`, token);
export const deleteWorkspace = (token: string, id: number) =>
  call<void>(`/${id}`, token, "DELETE");

export const addMember = (token: string, id: number, email: string, role: Role) =>
  call<void>(`/${id}/members`, token, "POST", { email, role });
export const changeRole = (token: string, id: number, userId: number, role: Role) =>
  call<void>(`/${id}/members/${userId}`, token, "PATCH", { role });
export const removeMember = (token: string, id: number, userId: number) =>
  call<void>(`/${id}/members/${userId}`, token, "DELETE");

export const addItem = (token: string, id: number, kind: ItemKind, title: string, text: string) =>
  call<Item>(`/${id}/items`, token, "POST", { kind, title, text });
export const updateItem = (
  token: string,
  id: number,
  itemId: number,
  title: string,
  text: string,
  version: number,
) => call<Item>(`/${id}/items/${itemId}`, token, "PUT", { title, text, version });
export const deleteItem = (token: string, id: number, itemId: number) =>
  call<void>(`/${id}/items/${itemId}`, token, "DELETE");

export const shareWorkflow = (token: string, id: number, workflowId: number) =>
  call<Item>(`/${id}/workflows`, token, "POST", { workflow_id: workflowId });
export const copyWorkflow = (token: string, id: number, itemId: number) =>
  call<{ workflow_id: number; name: string }>(
    `/${id}/items/${itemId}/copy-workflow`,
    token,
    "POST",
  );