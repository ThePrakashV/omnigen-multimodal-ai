// Backend URLs in one place. Change NEXT_PUBLIC_API_URL in .env.local, not in code.
export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export const API_URL = `${API_BASE_URL}/api/v1`;

// http -> ws, https -> wss
export const WS_URL = `${API_URL.replace(/^http/, "ws")}/ws`;