"use client";

import { useEffect, useState } from "react";
import { deleteDlRun, fetchDlRun, listDlRuns } from "@/lib/dlExtraApi";
import type { RunDetail, RunSummary } from "@/lib/dlExtraTypes";
import { MetricGrid, fmt } from "@/components/mllab/Charts";
import { errorText } from "@/components/mllab/errors";
import { LineChart } from "./Charts";

interface Props {
  token: string;
  refreshKey: number; // goes up when a job finishes, so the list reloads
  onAuthExpired: () => void;
}

function headline(run: RunSummary): string {
  const m = run.metrics;
  if (m.accuracy !== undefined) {
    return `accuracy ${fmt(m.accuracy)} (baseline ${fmt(m.baseline_accuracy)})`;
  }
  if (m.rmse !== undefined) {
    return `RMSE ${fmt(m.rmse)}, R2 ${fmt(m.r2)}`;
  }
  return "no scores";
}

export default function HistoryPanel({ token, refreshKey, onAuthExpired }: Props) {
  const [runs, setRuns] = useState<RunSummary[] | null>(null);
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const loaded = await listDlRuns(token);
        if (!cancelled) {
          setRuns(loaded);
        }
      } catch (err) {
        if (!cancelled) {
          setError(errorText(err, onAuthExpired) || null);
        }
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, [token, refreshKey, onAuthExpired]);

  async function open(runId: string) {
    setError(null);
    try {
      setDetail(await fetchDlRun(token, runId));
    } catch (err) {
      setError(errorText(err, onAuthExpired) || null);
    }
  }

  async function remove(runId: string) {
    setError(null);
    try {
      await deleteDlRun(token, runId);
      setRuns((current) => (current ?? []).filter((run) => run.run_id !== runId));
      setDetail((current) => (current && current.run_id === runId ? null : current));
    } catch (err) {
      setError(errorText(err, onAuthExpired) || null);
    }
  }

  return (
    <section aria-label="History" className="flex flex-col gap-3 rounded-lg border border-slate-700 p-3">
      <h2 className="text-sm font-semibold">Experiment history (MLflow)</h2>
      <p className="text-xs text-slate-500">
        Every finished run is stored in the local MLflow experiment omnigen-dl-studio and stays after a restart.
      </p>
      {error ? (
        <p role="alert" className="text-xs text-red-300">
          {error}
        </p>
      ) : null}
      {runs === null ? <p className="text-xs text-slate-400">Loading...</p> : null}
      {runs !== null && runs.length === 0 ? (
        <p className="text-xs text-slate-400">No finished run yet. Train a network first.</p>
      ) : null}

      <ul className="flex flex-col gap-1">
        {(runs ?? []).map((run) => (
          <li
            key={run.run_id}
            className="flex flex-wrap items-center justify-between gap-2 rounded border border-slate-800 px-2 py-1 text-xs"
          >
            <span>
              <b>{run.name}</b> - {headline(run)}
              <span className="text-slate-500"> - {new Date(run.started_at_ms).toLocaleString()}</span>
            </span>
            <span className="flex gap-2">
              <button onClick={() => void open(run.run_id)} className="rounded border border-slate-700 px-2 py-0.5 hover:bg-slate-800">
                Details
              </button>
              <button
                onClick={() => void remove(run.run_id)}
                aria-label={`Delete run ${run.name}`}
                className="rounded border border-slate-700 px-2 py-0.5 text-red-300 hover:bg-slate-800"
              >
                Delete
              </button>
            </span>
          </li>
        ))}
      </ul>

      {detail ? (
        <div aria-label="Run details" className="flex flex-col gap-2 rounded border border-slate-800 p-2">
          <p className="text-xs font-semibold">
            {detail.name} ({detail.status})
          </p>
          <MetricGrid
            items={[
              { label: "Network", value: detail.params["model.hidden_sizes"] ?? detail.arch ?? "-", hint: `${detail.params.n_parameters ?? "?"} weights` },
              { label: "Epochs", value: detail.params["train.epochs"] ?? "-", hint: `lr ${detail.params["train.learning_rate"] ?? "?"}, ${detail.params["train.optimizer"] ?? "?"}` },
              { label: "Peak RAM", value: detail.metrics["resources.peak_rss_mb"] === undefined ? "-" : `${fmt(detail.metrics["resources.peak_rss_mb"], 1)} MB` },
              { label: "Time", value: detail.metrics.train_seconds === undefined ? "-" : `${fmt(detail.metrics.train_seconds, 2)} s` },
            ]}
          />
          {detail.result ? (
            <LineChart
              title="Validation loss of this run"
              series={[{ label: "validation", color: "#fbbf24", values: detail.result.history.map((r) => r.val_loss) }]}
            />
          ) : (
            <p className="text-xs text-slate-500">The stored result file is not readable.</p>
          )}
        </div>
      ) : null}
    </section>
  );
}