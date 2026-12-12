"use client";

import { useEffect, useState, type ReactNode } from "react";
import { fetchAdminOverview } from "@/lib/adminApi";
import { ApiError } from "@/lib/api";
import type { AdminOverview, ServiceCheck } from "@/lib/adminTypes";
import { API_BASE_URL } from "@/lib/config";

const REFRESH_MS = 10_000;
const SERVICE_LABELS: Record<string, string> = {
  database: "PostgreSQL",
  redis: "Redis",
  ollama: "Ollama",
  comfyui: "ComfyUI",
};
const JOB_ORDER = ["queued", "running", "succeeded", "failed", "cancelled"];

function formatUptime(total: number): string {
  const d = Math.floor(total / 86400);
  const h = Math.floor((total % 86400) / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (d > 0) return `${d}d ${h}h ${m}m`;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
      <h2 className="mb-3 text-sm font-semibold text-slate-200">{title}</h2>
      {children}
    </section>
  );
}

function ServiceCard({ name, check }: { name: string; check: ServiceCheck }) {
  const ok = check.status === "ok";
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/40 p-3">
      <div className="flex items-center justify-between gap-2">
        <span className="text-sm font-medium">{SERVICE_LABELS[name] ?? name}</span>
        <span
          className={`rounded-full px-2 py-0.5 text-xs ${
            ok ? "bg-emerald-900/60 text-emerald-300" : "bg-red-900/60 text-red-300"
          }`}
        >
          {ok ? "OK" : "DOWN"}
        </span>
      </div>
      <p className="mt-1 text-xs text-slate-400">{check.detail}</p>
      <p className="text-xs text-slate-500">{check.latency_ms} ms</p>
    </div>
  );
}

interface Props {
  token: string;
  onAuthExpired: () => void;
}

export default function AdminDashboard({ token, onAuthExpired }: Props) {
  const [data, setData] = useState<AdminOverview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [auto, setAuto] = useState(true);
  const [refreshKey, setRefreshKey] = useState(0);

  // Load the overview whenever refreshKey changes (state is set inside promise callbacks).
  useEffect(() => {
    let cancelled = false;
    fetchAdminOverview(token)
      .then((result) => {
        if (cancelled) return;
        setData(result);
        setError(null);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 401) {
          onAuthExpired();
          return;
        }
        if (err instanceof ApiError && err.status === 403) {
          setError("Admin role venum.");
          return;
        }
        setError(err instanceof ApiError ? err.message : "Overview load aagala.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [token, refreshKey, onAuthExpired]);

  // Auto refresh every 10 seconds.
  useEffect(() => {
    if (!auto) return;
    const id = window.setInterval(() => setRefreshKey((k) => k + 1), REFRESH_MS);
    return () => window.clearInterval(id);
  }, [auto]);

  if (loading && !data) {
    return <p className="text-sm text-slate-400">Overview load aagudhu...</p>;
  }

  const cache = data?.cache;
  const hitRate =
    typeof cache?.hit_rate === "number" ? `${Math.round(cache.hit_rate * 100)}%` : "-";

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
        <div className="flex items-center gap-3">
          <span
            className={`rounded-full px-3 py-1 text-sm font-semibold ${
              data?.overall === "ok"
                ? "bg-emerald-900/60 text-emerald-300"
                : "bg-amber-900/60 text-amber-300"
            }`}
          >
            {data?.overall === "ok" ? "All systems OK" : "Degraded"}
          </span>
          {data && (
            <span className="text-xs text-slate-400">
              {data.app.name} v{data.app.version} ({data.app.environment}) - uptime{" "}
              {formatUptime(data.app.uptime_seconds)}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2 text-xs text-slate-400">
          {data && <span>Updated {new Date(data.generated_at).toLocaleTimeString()}</span>}
          <label className="flex items-center gap-1">
            <input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} />
            Auto 10s
          </label>
          <button
            onClick={() => setRefreshKey((k) => k + 1)}
            className="rounded-lg border border-slate-700 px-3 py-1 text-sm text-slate-100 hover:bg-slate-800"
          >
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <p className="rounded-lg border border-red-900 bg-red-950/40 p-3 text-sm text-red-300">
          {error}
        </p>
      )}

      {data && (
        <>
          <Section title="Services">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {Object.entries(data.services).map(([name, check]) => (
                <ServiceCard key={name} name={name} check={check} />
              ))}
            </div>
          </Section>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <Section title="WebSocket">
              <p className="text-2xl font-semibold">{data.websocket.connections}</p>
              <p className="text-xs text-slate-400">
                open connections, {data.websocket.users} user(s)
              </p>
            </Section>

            <Section title="Image jobs (in memory)">
              <ul className="space-y-1 text-sm">
                {JOB_ORDER.map((key) => (
                  <li key={key} className="flex justify-between">
                    <span className="text-slate-400">{key}</span>
                    <span>{data.image_jobs[key] ?? 0}</span>
                  </li>
                ))}
                <li className="flex justify-between border-t border-slate-800 pt-1">
                  <span className="text-slate-400">total</span>
                  <span>{data.image_jobs.total ?? 0}</span>
                </li>
              </ul>
            </Section>

            <Section title="Response cache (CAG)">
              {cache?.available === false ? (
                <p className="text-sm text-slate-400">Not available (Redis down)</p>
              ) : (
                <ul className="space-y-1 text-sm">
                  <li className="flex justify-between">
                    <span className="text-slate-400">enabled</span>
                    <span>{String(cache?.enabled ?? "-")}</span>
                  </li>
                  <li className="flex justify-between">
                    <span className="text-slate-400">hits / misses</span>
                    <span>
                      {cache?.hits ?? 0} / {cache?.misses ?? 0}
                    </span>
                  </li>
                  <li className="flex justify-between">
                    <span className="text-slate-400">hit rate</span>
                    <span>{hitRate}</span>
                  </li>
                </ul>
              )}
            </Section>
          </div>
        </>
      )}

      <Section title="Monitoring tools (open after 16C is running)">
        <div className="flex flex-wrap gap-2 text-sm">
          {[
            { label: "Raw /metrics", href: `${API_BASE_URL}/metrics` },
            { label: "Prometheus", href: "http://127.0.0.1:9090" },
            { label: "Grafana", href: "http://127.0.0.1:3001" },
          ].map((item) => (
            <a
              key={item.label}
              href={item.href}
              target="_blank"
              rel="noopener noreferrer"
              className="rounded-lg border border-slate-700 px-3 py-1 hover:bg-slate-800"
            >
              {item.label}
            </a>
          ))}
        </div>
      </Section>
    </div>
  );
}