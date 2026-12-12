import { ApiError } from "./api";
import { API_URL } from "./config";
import type {
  AudioImageAskResult,
  AudioImageCheckResult,
  ImageAnalyzeResult,
  ImageAskResult,
  MultimodalStatus,
  VideoAnalyzeResult,
} from "./multimodalTypes";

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
      message = "Request shape sari illa (HTTP 422). Fields check pannu.";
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
    // A cancelled request (user pressed Cancel) must stay an AbortError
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

// No Content-Type header here: the browser adds the multipart boundary itself.
function upload<T>(
  token: string,
  path: string,
  form: FormData,
  signal?: AbortSignal,
): Promise<T> {
  return call<T>(path, { method: "POST", body: form, signal }, token);
}

function withQuery(
  path: string,
  params: Record<string, string | number | undefined>,
): string {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== "") {
      query.set(key, String(value));
    }
  }
  const text = query.toString();
  return text ? `${path}?${text}` : path;
}

const BASE = "/multimodal";

export function fetchMultimodalStatus(token: string): Promise<MultimodalStatus> {
  return call<MultimodalStatus>(`${BASE}/status`, {}, token);
}

export function analyzeImage(
  token: string,
  file: File,
  conf: number,
  signal?: AbortSignal,
): Promise<ImageAnalyzeResult> {
  const form = new FormData();
  form.append("file", file);
  return upload<ImageAnalyzeResult>(token, withQuery(`${BASE}/image/analyze`, { conf }), form, signal);
}

export function askImage(
  token: string,
  file: File,
  question: string,
  conf: number,
  signal?: AbortSignal,
): Promise<ImageAskResult> {
  const form = new FormData();
  form.append("file", file);
  form.append("question", question);
  return upload<ImageAskResult>(token, withQuery(`${BASE}/image/ask`, { conf }), form, signal);
}

export interface VideoOptions {
  everySeconds: number;
  maxFrames: number;
  conf: number;
}

// Frame sampling plus YOLO can take a while on a CPU laptop, so this accepts a cancel signal.
export function analyzeVideo(
  token: string,
  file: File,
  options: VideoOptions,
  signal?: AbortSignal,
): Promise<VideoAnalyzeResult> {
  const form = new FormData();
  form.append("file", file);
  const path = withQuery(`${BASE}/video/analyze`, {
    every_seconds: options.everySeconds,
    max_frames: options.maxFrames,
    conf: options.conf,
  });
  return upload<VideoAnalyzeResult>(token, path, form, signal);
}

export interface VoiceOptions {
  conf: number;
  language?: string;
}

function voiceForm(image: File, audio: File): FormData {
  const form = new FormData();
  form.append("image", image);
  form.append("audio", audio);
  return form;
}

export function askByVoice(
  token: string,
  image: File,
  audio: File,
  options: VoiceOptions,
  signal?: AbortSignal,
): Promise<AudioImageAskResult> {
  const path = withQuery(`${BASE}/audio-image/ask`, { conf: options.conf, language: options.language });
  return upload<AudioImageAskResult>(token, path, voiceForm(image, audio), signal);
}

export function checkByVoice(
  token: string,
  image: File,
  audio: File,
  options: VoiceOptions,
  signal?: AbortSignal,
): Promise<AudioImageCheckResult> {
  const path = withQuery(`${BASE}/audio-image/check`, { conf: options.conf, language: options.language });
  return upload<AudioImageCheckResult>(token, path, voiceForm(image, audio), signal);
}