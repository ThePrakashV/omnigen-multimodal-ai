import { ApiError } from "./api";
import { API_URL } from "./config";

// Phase 27: types and calls for /api/v1/assistant (same shapes as src/schemas/assistant.py)

export interface AssistantTask {
  id: number;
  title: string;
  due_at: string | null;
  done: boolean;
  notified: boolean;
  created_at: string;
}

export interface CommandResult {
  handled: boolean;
  reply: string;
}

async function call<T>(path: string, token: string, method = "GET", body?: unknown): Promise<T> {
  const headers = new Headers({ Authorization: `Bearer ${token}` });
  if (body !== undefined) headers.set("Content-Type", "application/json");

  let res: Response;
  try {
    res = await fetch(`${API_URL}/assistant${path}`, {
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
  // DELETE answers 204 with no body
  return (res.status === 204 ? undefined : await res.json()) as T;
}

export const fetchTasks = (token: string) => call<AssistantTask[]>("/tasks", token);

export const createTask = (token: string, title: string, dueAt: string | null) =>
  call<AssistantTask>("/tasks", token, "POST", { title, due_at: dueAt });

export const setTaskDone = (token: string, taskId: number, done: boolean) =>
  call<AssistantTask>(`/tasks/${taskId}`, token, "PATCH", { done });

export const deleteTask = (token: string, taskId: number) =>
  call<void>(`/tasks/${taskId}`, token, "DELETE");

export const fetchDueReminders = (token: string) =>
  call<AssistantTask[]>("/reminders/due", token, "POST");

export const sendCommand = (token: string, text: string) =>
  call<CommandResult>("/command", token, "POST", {
    text,
    // getTimezoneOffset() is minutes WEST of UTC, the server wants minutes east
    tz_offset_minutes: -new Date().getTimezoneOffset(),
  });