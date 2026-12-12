"use client";

import { useState, type ChangeEvent } from "react";
import { ApiError, analyzeCsv } from "@/lib/api";
import type { DataColumn, DataReport } from "@/lib/types";

interface Props {
  token: string;
  // Called when the backend says the login token is no longer valid.
  onAuthExpired: () => void;
}

// Same as the backend limit (5 MB).
const MAX_BYTES = 5 * 1024 * 1024;

function formatSize(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function fmt(value: number | null): string {
  if (value === null) return "-";
  return Number.isInteger(value) ? String(value) : value.toFixed(2);
}

function Card({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
      <p className="text-xs text-slate-500">{label}</p>
      <p className="text-lg font-semibold text-slate-100">{value}</p>
    </div>
  );
}

function Histogram({ column }: { column: DataColumn }) {
  const hist = column.histogram;
  if (!hist) return null;
  const max = Math.max(...hist.counts, 1);
  return (
    <div className="mt-2">
      <div className="flex h-16 items-end gap-1">
        {hist.counts.map((count, i) => (
          <div
            key={i}
            title={`${fmt(hist.edges[i])} to ${fmt(hist.edges[i + 1])}: ${count}`}
            className="flex-1 rounded-t bg-indigo-500"
            style={{ height: `${Math.max((count / max) * 100, count > 0 ? 4 : 0)}%` }}
          />
        ))}
      </div>
      <div className="mt-1 flex justify-between text-xs text-slate-500">
        <span>{fmt(hist.edges[0])}</span>
        <span>{fmt(hist.edges[hist.edges.length - 1])}</span>
      </div>
    </div>
  );
}

function cellStyle(value: number | null): React.CSSProperties {
  if (value === null) return {};
  const alpha = Math.min(Math.abs(value), 1) * 0.8;
  return {
    backgroundColor:
      value >= 0 ? `rgba(99, 102, 241, ${alpha})` : `rgba(239, 68, 68, ${alpha})`,
  };
}

export default function DataPanel({ token, onAuthExpired }: Props) {
  const [file, setFile] = useState<File | null>(null);
  const [report, setReport] = useState<DataReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function onFileChange(e: ChangeEvent<HTMLInputElement>) {
    const picked = e.target.files?.[0];
    // Reset so the same file can be chosen again later.
    e.target.value = "";
    if (!picked) return;

    if (!picked.name.toLowerCase().endsWith(".csv")) {
      setError("CSV file (.csv) mattum select pannu.");
      return;
    }
    if (picked.size > MAX_BYTES) {
      setError(`File romba periyadhu (${formatSize(picked.size)}). Limit 5 MB.`);
      return;
    }
    setError(null);
    setReport(null);
    setFile(picked);
  }

  async function onAnalyze() {
    if (!file || busy) return;
    setBusy(true);
    setError(null);
    try {
      setReport(await analyzeCsv(token, file));
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        onAuthExpired();
        return;
      }
      setError(err instanceof Error ? err.message : "Analysis aagala");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex flex-col gap-4">
      {/* 1. Upload */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
        <h2 className="mb-3 text-sm font-semibold text-slate-200">1. CSV select pannu</h2>
        <div className="flex flex-wrap items-center gap-3">
          <label className="cursor-pointer rounded-lg border border-slate-700 px-3 py-2 text-sm hover:bg-slate-800">
            Choose CSV
            <input
              type="file"
              accept=".csv,text/csv"
              onChange={onFileChange}
              disabled={busy}
              className="hidden"
            />
          </label>
          <span className="text-sm text-slate-400">
            {file ? `${file.name} (${formatSize(file.size)})` : "CSV innum select aagala"}
          </span>
          <button
            onClick={onAnalyze}
            disabled={!file || busy}
            className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium hover:bg-indigo-500 disabled:opacity-50"
          >
            {busy ? "Analyzing..." : "Analyze"}
          </button>
        </div>
        <p className="mt-2 text-xs text-slate-500">
          UTF-8 CSV, max 5 MB, max 100,000 rows, max 100 columns.
        </p>
      </section>

      {error && (
        <p role="alert" className="rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300">
          {error}
        </p>
      )}

      {report && (
        <>
          {/* 2. Summary */}
          <section className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
            <h2 className="mb-3 text-sm font-semibold text-slate-200">
              2. Summary ({report.filename})
            </h2>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <Card label="Rows" value={report.rows.toLocaleString()} />
              <Card label="Columns" value={String(report.column_count)} />
              <Card label="Duplicate rows" value={String(report.duplicate_rows)} />
              <Card label="Missing cells" value={String(report.missing_cells)} />
            </div>
            <p className="mt-2 text-xs text-slate-500">Analysis time: {report.elapsed_ms} ms</p>
          </section>

          {/* 3. Columns */}
          <section className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
            <h2 className="mb-3 text-sm font-semibold text-slate-200">3. Columns</h2>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              {report.columns.map((col) => (
                <article
                  key={col.name}
                  className="rounded-xl border border-slate-800 bg-slate-900 p-3"
                >
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="truncate text-sm font-medium" title={col.name}>
                      {col.name}
                    </h3>
                    <span className="shrink-0 rounded-full bg-slate-800 px-2 py-0.5 text-xs text-slate-300">
                      {col.kind}
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-slate-500">
                    {col.unique} unique · {col.missing} missing ({col.missing_pct}%)
                  </p>

                  {col.stats && (
                    <dl className="mt-2 grid grid-cols-5 gap-1 text-center text-xs">
                      {(["min", "mean", "median", "max", "std"] as const).map((k) => (
                        <div key={k} className="rounded bg-slate-800 px-1 py-1">
                          <dt className="text-slate-500">{k}</dt>
                          <dd className="text-slate-200">{fmt(col.stats ? col.stats[k] : null)}</dd>
                        </div>
                      ))}
                    </dl>
                  )}

                  <Histogram column={col} />

                  {col.top_values.length > 0 && (
                    <ul className="mt-2 space-y-1 text-xs">
                      {col.top_values.map((tv) => (
                        <li
                          key={tv.value}
                          className="flex items-center justify-between rounded bg-slate-800 px-2 py-1"
                        >
                          <span className="truncate" title={tv.value}>
                            {tv.value}
                          </span>
                          <span className="text-slate-400">{tv.count}</span>
                        </li>
                      ))}
                    </ul>
                  )}
                </article>
              ))}
            </div>
          </section>

          {/* 4. Correlation */}
          <section className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
            <h2 className="mb-3 text-sm font-semibold text-slate-200">4. Correlation</h2>
            {!report.correlation ? (
              <p className="text-sm text-slate-500">
                Correlation-ku kurainjadhu 2 numeric columns venum.
              </p>
            ) : (
              <div className="overflow-x-auto">
                <table className="text-xs">
                  <thead>
                    <tr>
                      <th className="p-2" />
                      {report.correlation.columns.map((c) => (
                        <th key={c} className="p-2 text-slate-400">
                          {c}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {report.correlation.matrix.map((row, i) => (
                      <tr key={report.correlation?.columns[i]}>
                        <th className="p-2 text-left text-slate-400">
                          {report.correlation?.columns[i]}
                        </th>
                        {row.map((value, j) => (
                          <td
                            key={j}
                            className="p-2 text-center text-slate-100"
                            style={cellStyle(value)}
                          >
                            {value === null ? "-" : value.toFixed(2)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="mt-2 text-xs text-slate-500">
                  Indigo = positive, red = negative. 1.00 = full match.
                </p>
              </div>
            )}
          </section>

          {/* 5. Preview */}
          <section className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
            <h2 className="mb-3 text-sm font-semibold text-slate-200">
              5. Preview (first {report.preview.rows.length} rows)
            </h2>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr>
                    {report.preview.columns.map((c) => (
                      <th key={c} className="border-b border-slate-700 p-2 text-slate-400">
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {report.preview.rows.map((row, i) => (
                    <tr key={i}>
                      {row.map((cell, j) => (
                        <td key={j} className="border-b border-slate-800 p-2">
                          {cell ?? <span className="text-slate-600">missing</span>}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}