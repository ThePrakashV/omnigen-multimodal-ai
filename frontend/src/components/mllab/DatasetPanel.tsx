"use client";

import { useRef, useState } from "react";
import { deleteDataset, fetchProfile, uploadDataset } from "@/lib/mlLabApi";
import type { DatasetMeta, MlStatus, ProfileReport } from "@/lib/mlLabTypes";
import { Histogram } from "./Charts";
import { errorText, formatBytes } from "./errors";

interface Props {
  token: string;
  status: MlStatus;
  datasets: DatasetMeta[];
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  onUploaded: (meta: DatasetMeta) => void;
  onDeleted: (id: string) => void;
  onError: (message: string) => void;
  onAuthExpired: () => void;
}

// The full profile (Phase 11 Data Engine). Mounted with key={dataset id}, so it resets by itself.
function FullProfile({
  token,
  datasetId,
  onError,
  onAuthExpired,
}: {
  token: string;
  datasetId: string;
  onError: (message: string) => void;
  onAuthExpired: () => void;
}) {
  const [profile, setProfile] = useState<ProfileReport | null>(null);
  const [loading, setLoading] = useState(false);

  async function load() {
    setLoading(true);
    try {
      setProfile(await fetchProfile(token, datasetId));
    } catch (err) {
      onError(errorText(err, onAuthExpired));
    } finally {
      setLoading(false);
    }
  }

  if (!profile) {
    return (
      <button
        onClick={load}
        disabled={loading}
        className="w-fit rounded-lg border border-slate-700 px-3 py-1 text-sm hover:bg-slate-800 disabled:opacity-50"
      >
        {loading ? "Loading profile..." : "Show full profile (histograms, preview)"}
      </button>
    );
  }

  return (
    <div className="flex flex-col gap-3">
      <div className="grid gap-3 sm:grid-cols-2">
        {profile.columns
          .filter((c) => c.histogram)
          .map((c) => (
            <div key={c.name} className="rounded-lg border border-slate-800 p-2">
              <div className="mb-1 text-xs text-slate-300">
                {c.name}
                {c.stats ? (
                  <span className="text-slate-500">
                    {" "}
                    mean {c.stats.mean ?? "-"}, median {c.stats.median ?? "-"}
                  </span>
                ) : null}
              </div>
              {c.histogram ? (
                <Histogram label={c.name} counts={c.histogram.counts} edges={c.histogram.edges} />
              ) : null}
            </div>
          ))}
      </div>
      <div className="overflow-x-auto">
        <table className="text-xs">
          <caption className="pb-1 text-left text-slate-400">First rows</caption>
          <thead>
            <tr>
              {profile.preview.columns.map((name) => (
                <th key={name} className="border-b border-slate-700 px-2 py-1 text-left font-normal text-slate-400">
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {profile.preview.rows.map((row, i) => (
              <tr key={i}>
                {row.map((cell, j) => (
                  <td key={j} className="px-2 py-1 text-slate-300">
                    {cell ?? <span className="text-slate-600">missing</span>}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function DatasetPanel({
  token,
  status,
  datasets,
  selectedId,
  onSelect,
  onUploaded,
  onDeleted,
  onError,
  onAuthExpired,
}: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [uploading, setUploading] = useState(false);
  const selected = datasets.find((d) => d.id === selectedId) ?? null;
  const { limits } = status;

  async function handleFile(file: File | undefined) {
    if (!file) {
      return;
    }
    if (!file.name.toLowerCase().endsWith(".csv")) {
      onError("Only .csv files are supported.");
      return;
    }
    if (file.size > limits.max_upload_bytes) {
      onError(`File is too large (limit ${formatBytes(limits.max_upload_bytes)}).`);
      return;
    }
    setUploading(true);
    try {
      onUploaded(await uploadDataset(token, file));
    } catch (err) {
      onError(errorText(err, onAuthExpired));
    } finally {
      setUploading(false);
      if (inputRef.current) {
        inputRef.current.value = "";
      }
    }
  }

  async function handleDelete(dataset: DatasetMeta) {
    if (!window.confirm(`Delete dataset "${dataset.name}"?`)) {
      return;
    }
    try {
      await deleteDataset(token, dataset.id);
      onDeleted(dataset.id);
    } catch (err) {
      onError(errorText(err, onAuthExpired));
    }
  }

  return (
    <section aria-label="Datasets" className="flex flex-col gap-3 rounded-lg border border-slate-700 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold">1. Datasets</h2>
        <p className="text-xs text-slate-500">
          CSV, UTF-8, up to {formatBytes(limits.max_upload_bytes)}, {limits.max_rows.toLocaleString()} rows,{" "}
          {limits.max_columns} columns, {limits.max_datasets_per_user} datasets
        </p>
      </div>

      <div>
        <input
          ref={inputRef}
          type="file"
          accept=".csv,text/csv"
          aria-label="Upload a CSV dataset"
          disabled={uploading}
          onChange={(e) => void handleFile(e.target.files?.[0])}
          className="block w-full text-sm text-slate-300 file:mr-3 file:rounded-lg file:border file:border-slate-700 file:bg-slate-900 file:px-3 file:py-1 file:text-slate-200"
        />
        {uploading ? <p className="mt-1 text-xs text-slate-400">Uploading...</p> : null}
      </div>

      {datasets.length === 0 ? (
        <p className="text-sm text-slate-500">No datasets yet. Upload a CSV to start.</p>
      ) : (
        <ul className="flex flex-col gap-1">
          {datasets.map((d) => (
            <li
              key={d.id}
              className={`flex items-center justify-between gap-2 rounded-lg border px-3 py-2 text-sm ${
                d.id === selectedId ? "border-indigo-500 bg-indigo-950/40" : "border-slate-800"
              }`}
            >
              <button
                onClick={() => onSelect(d.id === selectedId ? null : d.id)}
                aria-pressed={d.id === selectedId}
                className="min-w-0 flex-1 text-left"
              >
                <span className="font-medium">{d.name}</span>
                <span className="block text-xs text-slate-400">
                  {d.profile.rows} rows x {d.profile.columns} columns, {formatBytes(d.size_bytes)}
                </span>
              </button>
              <button
                onClick={() => void handleDelete(d)}
                aria-label={`Delete ${d.name}`}
                className="rounded-lg border border-slate-700 px-2 py-1 text-xs hover:bg-slate-800"
              >
                Delete
              </button>
            </li>
          ))}
        </ul>
      )}

      {selected ? (
        <div className="flex flex-col gap-3 border-t border-slate-800 pt-3">
          <div className="text-xs text-slate-300">
            {selected.profile.rows} rows, {selected.profile.columns} columns,{" "}
            {selected.profile.missing_cells} missing cells, {selected.profile.duplicate_rows} duplicate rows
          </div>
          {selected.profile.warnings.length > 0 ? (
            <ul className="flex flex-col gap-1 rounded-lg border border-amber-900 bg-amber-950/40 p-2 text-xs text-amber-200">
              {selected.profile.warnings.map((warning) => (
                <li key={warning}>{warning}</li>
              ))}
            </ul>
          ) : null}
          <div className="overflow-x-auto">
            <table className="text-xs">
              <thead>
                <tr className="text-left text-slate-400">
                  <th className="px-2 py-1 font-normal">Column</th>
                  <th className="px-2 py-1 font-normal">Type</th>
                  <th className="px-2 py-1 font-normal">Missing</th>
                  <th className="px-2 py-1 font-normal">Unique</th>
                </tr>
              </thead>
              <tbody>
                {selected.profile.column_info.map((c) => (
                  <tr key={c.name} className="border-t border-slate-800">
                    <td className="px-2 py-1 text-slate-200">{c.name}</td>
                    <td className="px-2 py-1 text-slate-400">{c.kind}</td>
                    <td className="px-2 py-1 text-slate-400">
                      {c.missing} ({c.missing_pct}%)
                    </td>
                    <td className="px-2 py-1 text-slate-400">{c.unique}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <FullProfile
            key={selected.id}
            token={token}
            datasetId={selected.id}
            onError={onError}
            onAuthExpired={onAuthExpired}
          />
        </div>
      ) : null}
    </section>
  );
}