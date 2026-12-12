"use client";

import { useCallback, useEffect, useState } from "react";
import { Section, button, field } from "@/components/knowledge/ui";
import { ApiError } from "@/lib/api";
import {
  configurePlugin,
  discoverPlugins,
  fetchPluginActivity,
  fetchPlugins,
  installPlugin,
  registerPlugin,
  removePlugin,
  setPluginEnabled,
  testPlugin,
  type ConfigValue,
  type DiscoveredPlugin,
  type PluginActivity,
  type PluginInfo,
  type PluginList,
} from "@/lib/pluginApi";

interface Props {
  token: string;
  onAuthExpired: () => void;
}

const PERMISSION_TEXT: Record<string, string> = {
  compute: "Text / numbers mattum process pannum (approval illaama odum)",
  network: "Network use pannum (ovvoru call-kum approval)",
  file_read: "Files padikkum (ovvoru call-kum approval)",
  file_write: "Files ezhudhum (ovvoru call-kum approval)",
};

interface CardProps {
  token: string;
  plugin: PluginInfo;
  isAdmin: boolean;
  busy: boolean;
  act: (work: () => Promise<PluginList>) => void;
  fail: (err: unknown) => void;
  onTested: () => void;
}

function PluginCard({ token, plugin, isAdmin, busy, act, fail, onTested }: CardProps) {
  const [version, setVersion] = useState(plugin.installed_version ?? plugin.version);
  const [agreed, setAgreed] = useState(false);
  const [draft, setDraft] = useState<Record<string, string>>({});
  const [tool, setTool] = useState(plugin.tools[0]?.name ?? "");
  const [args, setArgs] = useState('{"text": "one two three"}');
  const [output, setOutput] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);

  const permissions = plugin.permissions_by_version[version] ?? [];
  const installed = plugin.installed_version !== null;

  function saveConfig() {
    const values: Record<string, ConfigValue> = {};
    for (const [key, text] of Object.entries(draft)) {
      const type = plugin.config_fields[key].type;
      if (type === "string") values[key] = text;
      else if (type === "boolean") values[key] = text === "true";
      else if (text.trim() !== "" && !Number.isNaN(Number(text))) values[key] = Number(text);
      else {
        fail(new Error(`'${key}' oru number-a irukkanum`));
        return;
      }
    }
    act(() => configurePlugin(token, plugin.id, values));
    setDraft({});
  }

  async function runTest() {
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(args) as Record<string, unknown>;
    } catch {
      fail(new Error("Arguments valid JSON illa"));
      return;
    }
    setTesting(true);
    setOutput(null);
    try {
      const result = await testPlugin(token, plugin.id, tool, parsed);
      setOutput(`${result.output}\n(${(result.elapsed_ms / 1000).toFixed(1)} s)`);
    } catch (err) {
      fail(err);
    } finally {
      setTesting(false);
      onTested();
    }
  }

  return (
    <article className="flex flex-col gap-2 rounded-xl border border-slate-800 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold">
          {plugin.name} <span className="text-xs text-slate-400">v{plugin.version}</span>
        </h3>
        <span
          className={`rounded-full px-2 text-xs ${
            plugin.enabled ? "bg-emerald-950 text-emerald-300" : "bg-slate-800 text-slate-400"
          }`}
        >
          {plugin.enabled ? "Active" : installed ? "Installed, inactive" : "Not installed"}
        </span>
      </div>
      <p className="text-xs text-slate-400">
        {plugin.description} ({plugin.type === "mcp_local" ? "local MCP" : "UTCP HTTP"})
      </p>
      <ul className="list-disc pl-5 text-xs text-slate-300">
        {plugin.tools.map((t) => (
          <li key={t.name}>
            <b>{t.name}</b>: {t.description}
          </li>
        ))}
      </ul>
      {plugin.problem && <p className="text-xs text-red-300">{plugin.problem}</p>}

      {isAdmin && (
        <>
          <div className="rounded-lg bg-slate-900 p-2 text-xs">
            <p className="mb-1 text-slate-400">Permissions (v{version})</p>
            {permissions.map((p) => (
              <p key={p}>
                <b>{p}</b>: {PERMISSION_TEXT[p] ?? p}
              </p>
            ))}
            {plugin.type === "mcp_local" && (
              <p className="mt-1 text-amber-300">
                Local plugin sandbox illa: code-a padichu nambina dhaan install pannunga.
              </p>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <label className="text-xs text-slate-400">
              Version{" "}
              <select
                value={version}
                onChange={(e) => {
                  setVersion(e.target.value);
                  setAgreed(false);
                }}
                className={field}
              >
                {plugin.versions.map((v) => (
                  <option key={v} value={v}>
                    {v}
                  </option>
                ))}
              </select>
            </label>
            <label className="flex items-center gap-1 text-xs">
              <input type="checkbox" checked={agreed} onChange={(e) => setAgreed(e.target.checked)} />
              Permissions-a approve panren
            </label>
            <button
              className={button}
              disabled={busy || !agreed}
              onClick={() => {
                setAgreed(false);
                act(() => installPlugin(token, plugin.id, version, permissions));
              }}
            >
              {installed ? "Change version / reinstall" : "Install"}
            </button>
            {installed && (
              <button
                className={button}
                disabled={busy}
                onClick={() => act(() => setPluginEnabled(token, plugin.id, !plugin.enabled))}
              >
                {plugin.enabled ? "Deactivate" : "Activate"}
              </button>
            )}
            <button
              className={button}
              disabled={busy}
              onClick={() => {
                if (window.confirm(`${plugin.name} remove pannava?`)) {
                  act(() => removePlugin(token, plugin.id));
                }
              }}
            >
              Remove
            </button>
          </div>

          {installed && Object.keys(plugin.config_fields).length > 0 && (
            <div className="flex flex-wrap items-end gap-2">
              {Object.entries(plugin.config_fields).map(([key, spec]) => (
                <label key={key} className="flex flex-col gap-1 text-xs text-slate-400">
                  {spec.description || key}
                  <input
                    value={draft[key] ?? String(plugin.config[key] ?? "")}
                    onChange={(e) => setDraft((d) => ({ ...d, [key]: e.target.value }))}
                    className={field}
                  />
                </label>
              ))}
              <button
                className={button}
                disabled={busy || Object.keys(draft).length === 0}
                onClick={saveConfig}
              >
                Save settings
              </button>
            </div>
          )}

          {plugin.enabled && (
            <div className="flex flex-col gap-2 border-t border-slate-800 pt-2">
              <div className="flex flex-wrap gap-2">
                <select value={tool} onChange={(e) => setTool(e.target.value)} className={field} aria-label="Tool">
                  {plugin.tools.map((t) => (
                    <option key={t.name} value={t.name}>
                      {t.name}
                    </option>
                  ))}
                </select>
                <input
                  value={args}
                  onChange={(e) => setArgs(e.target.value)}
                  aria-label="Arguments JSON"
                  className={`${field} min-w-0 flex-1 font-mono`}
                />
                <button className={button} disabled={testing} onClick={runTest}>
                  {testing ? "Running..." : "Test"}
                </button>
              </div>
              {output !== null && (
                <pre className="whitespace-pre-wrap break-words rounded-lg bg-slate-900 p-2 text-xs">
                  {output}
                </pre>
              )}
            </div>
          )}
        </>
      )}
    </article>
  );
}

export default function PluginMarketplace({ token, onAuthExpired }: Props) {
  const [data, setData] = useState<PluginList | null>(null);
  const [found, setFound] = useState<DiscoveredPlugin[]>([]);
  const [activity, setActivity] = useState<PluginActivity[]>([]);
  const [manifest, setManifest] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fail = useCallback(
    (err: unknown) => {
      if (err instanceof ApiError && err.status === 401) {
        onAuthExpired();
        return;
      }
      setError(err instanceof Error ? err.message : "Plugin action aagala");
    },
    [onAuthExpired],
  );

  const loadAdmin = useCallback(async () => {
    const [folders, rows] = await Promise.all([
      discoverPlugins(token),
      fetchPluginActivity(token),
    ]);
    setFound(folders);
    setActivity(rows);
  }, [token]);

  useEffect(() => {
    let cancelled = false;
    fetchPlugins(token)
      .then(async (list) => {
        if (cancelled) return;
        setData(list);
        if (list.is_admin) await loadAdmin();
      })
      .catch((err: unknown) => {
        if (!cancelled) fail(err);
      });
    return () => {
      cancelled = true;
    };
  }, [token, fail, loadAdmin]);

  async function act(work: () => Promise<PluginList>) {
    setBusy(true);
    setError(null);
    try {
      const list = await work();
      setData(list);
      if (list.is_admin) await loadAdmin();
    } catch (err) {
      fail(err);
    } finally {
      setBusy(false);
    }
  }

  function upload() {
    let parsed: unknown;
    try {
      parsed = JSON.parse(manifest);
    } catch {
      setError("Manifest valid JSON illa");
      return;
    }
    act(() => registerPlugin(token, { manifest: parsed }));
  }

  const isAdmin = data?.is_admin ?? false;

  return (
    <div className="flex flex-col gap-4">
      {error && (
        <div
          role="alert"
          className="flex items-center justify-between gap-2 rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300"
        >
          <span>{error}</span>
          <button className="underline" onClick={() => setError(null)}>
            Close
          </button>
        </div>
      )}

      <Section title={`Plugins (${data?.plugins.length ?? 0})`}>
        {data && data.plugins.length === 0 && (
          <p className="text-xs text-slate-400">
            {isAdmin ? "Innum edhuvum register pannala." : "Active plugins illa."}
          </p>
        )}
        <div className="flex flex-col gap-3">
          {data?.plugins.map((plugin) => (
            <PluginCard
              key={`${plugin.id}-${plugin.installed_version}`}
              token={token}
              plugin={plugin}
              isAdmin={isAdmin}
              busy={busy}
              act={act}
              fail={fail}
              onTested={() => void loadAdmin().catch(fail)}
            />
          ))}
        </div>
      </Section>

      {isAdmin && (
        <>
          <Section title="Discover (plugins folder)">
            {found.length === 0 && (
              <p className="text-xs text-slate-400">backend\plugins folder kaali.</p>
            )}
            <ul className="flex flex-col gap-2">
              {found.map((item) => (
                <li key={item.folder} className="flex flex-wrap items-center gap-2 text-sm">
                  <span>
                    {item.folder}
                    {item.manifest && ` · ${item.manifest.name} v${item.manifest.version}`}
                  </span>
                  {item.error && <span className="text-xs text-red-300">{item.error}</span>}
                  <button
                    className={button}
                    disabled={busy || item.registered || item.error !== null}
                    onClick={() => act(() => registerPlugin(token, { folder: item.folder }))}
                  >
                    {item.registered ? "Registered" : "Register"}
                  </button>
                </li>
              ))}
            </ul>
          </Section>

          <Section title="Custom UTCP plugin (manifest)">
            <textarea
              value={manifest}
              onChange={(e) => setManifest(e.target.value)}
              rows={6}
              aria-label="Plugin manifest JSON"
              placeholder="plugin.json content (type: utcp_http) inga paste pannunga"
              className={`${field} w-full resize-y p-3 font-mono`}
            />
            <div className="mt-2 flex justify-end">
              <button className={button} disabled={busy || manifest.trim() === ""} onClick={upload}>
                Register manifest
              </button>
            </div>
          </Section>

          <Section title="Activity">
            {activity.length === 0 && <p className="text-xs text-slate-400">Innum onnum illa.</p>}
            <ul className="flex max-h-64 flex-col gap-1 overflow-y-auto text-xs text-slate-300">
              {activity.map((row) => (
                <li key={row.id}>
                  {new Date(row.created_at).toLocaleString()} · user {row.user_id ?? "system"} ·{" "}
                  {row.action} · {row.target} {row.detail}
                </li>
              ))}
            </ul>
          </Section>
        </>
      )}
    </div>
  );
}