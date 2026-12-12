import { ApiError } from "./api";
import type { AdminOverview } from "./adminTypes";
import { API_URL } from "./config";

// GET /admin/overview (admin only). Throws ApiError for network problems and non-2xx answers.
export async function fetchAdminOverview(token: string): Promise<AdminOverview> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}/admin/overview`, {
      headers: { Authorization: `Bearer ${token}` },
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
    try {
      const body = await res.json();
      if (body && body.error) {
        code = body.error.code ?? code;
        message = body.error.message ?? message;
      }
    } catch {
      // not JSON, keep the default message
    }
    throw new ApiError(res.status, code, message, null);
  }
  return (await res.json()) as AdminOverview;
}