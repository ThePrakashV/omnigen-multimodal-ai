import { ApiError } from "./api";
import { API_URL } from "./config";

// Phase 29: types and calls for /api/v1/plugins (same shapes as src/schemas/plugins.py)

export type ConfigValue = string | number | boolean;

export interface ConfigField {
  type: "string" | "integer" | "number" | "boolean";
  default: ConfigValue;
  description: string;
}

export interface PluginInfo {
  id: string;
  name: string;
  description: string;
  type: "mcp_local" | "utcp_http";
  version: string;
  versions: string[];
  permissions_by_version: Record<string, string[]>;
  installed_version: string | null;
  enabled: boolean;
  tools: { name: string; description: string }[];
  config_fields: Record<string, ConfigField>;
  config: Record<string, ConfigValue>;
  problem: string | null;
}

export interface PluginList {
  is_admin: boolean;
  app_version: string;
  plugins: PluginInfo[];
}

export interface DiscoveredPlugin {
  folder: string;
  manifest: { name?: string; version?: string; permissions?: string[] } | null;
  error: string | null;
  registered: boolean;
}

export interface PluginActivity {
  id: number;
  user_id: number | null;
  action: string;
  target: string;
  detail: string;
  created_at: string;
}

async function call<T>(path: string, token: string, method = "GET", body?: unknown): Promise<T> {
  const headers = new Headers({ Authorization: `Bearer ${token}` });
  if (body !== undefined) headers.set("Content-Type", "application/json");

  let res: Response;
  try {
    res = await fetch(`${API_URL}/plugins${path}`, {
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
  return (await res.json()) as T;
}

const id = encodeURIComponent;

export const fetchPlugins = (token: string) => call<PluginList>("", token);
export const discoverPlugins = (token: string) => call<DiscoveredPlugin[]>("/discover", token);
export const fetchPluginActivity = (token: string) => call<PluginActivity[]>("/activity", token);

export const registerPlugin = (
  token: string,
  body: { folder: string } | { manifest: unknown },
) => call<PluginList>("/register", token, "POST", body);

export const installPlugin = (token: string, plugin: string, version: string, permissions: string[]) =>
  call<PluginList>(`/${id(plugin)}/install`, token, "POST", { version, permissions });

export const setPluginEnabled = (token: string, plugin: string, enabled: boolean) =>
  call<PluginList>(`/${id(plugin)}/${enabled ? "enable" : "disable"}`, token, "POST");

export const configurePlugin = (
  token: string,
  plugin: string,
  values: Record<string, ConfigValue>,
) => call<PluginList>(`/${id(plugin)}/config`, token, "PUT", { values });

export const removePlugin = (token: string, plugin: string) =>
  call<PluginList>(`/${id(plugin)}`, token, "DELETE");

export const testPlugin = (
  token: string,
  plugin: string,
  tool: string,
  args: Record<string, unknown>,
) =>
  call<{ output: string; elapsed_ms: number }>(`/${id(plugin)}/test`, token, "POST", {
    tool,
    arguments: args,
  });