import { ApiError } from "./api";
import { API_URL } from "./config";
import type { SpeakBody, TtsStatus, TtsVoiceList } from "./ttsTypes";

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
    }
  } catch {
    // not JSON, keep the default message
  }
  return new ApiError(res.status, code, message, details);
}

async function call(
  path: string,
  init: RequestInit,
  token: string,
): Promise<Response> {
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
  return res;
}

export async function fetchTtsStatus(token: string): Promise<TtsStatus> {
  const res = await call("/tts/status", {}, token);
  return (await res.json()) as TtsStatus;
}

export async function fetchTtsVoices(token: string): Promise<TtsVoiceList> {
  const res = await call("/tts/voices", {}, token);
  return (await res.json()) as TtsVoiceList;
}

// Returns the WAV audio as a Blob. Pass a signal to cancel a slow request.
export async function fetchSpeech(
  token: string,
  body: SpeakBody,
  signal?: AbortSignal,
): Promise<Blob> {
  const res = await call(
    "/tts/speak",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    },
    token,
  );
  return await res.blob();
}