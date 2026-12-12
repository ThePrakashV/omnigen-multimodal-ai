"use client";

import type { RunSummary } from "@/lib/mlLabTypes";
import { fmt } from "./Charts";

interface Props {
  runs: RunSummary[];
  activeRunId: string | null;
  onView: (runId: string) => void;
  onDelete: (run: RunSummary) => void;
}

// One headline number per task, so the list is easy to scan
function headline(run: RunSummary): string {
  const m = run.metrics;
  if (run.task === "classification") {
    return `accuracy ${fmt(m.accuracy)}`;
  }
  if (run.task === "regression") {
    return `R2 ${fmt(m.r2)}`;
  }
  return `silhouette ${fmt(m.silhouette)}`;
}

export default function HistoryPanel({ runs, activeRunId, onView, onDelete }: Props) {
  return (
    <section aria-label="Experiment history" className="flex flex-col gap-2 rounded-lg border border-slate-700 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold">4. Experiment history</h2>
        <p className="text-xs text-slate-500">Saved in MLflow, so it survives a server restart.</p>
      </div>
      {runs.length === 0 ? (
        <p className="text-sm text-slate-500">No finished experiments yet.</p>
      ) : (
        <ul className="flex flex-col gap-1">
          {runs.map((run) => (
            <li
              key={run.run_id}
              className={`flex items-center justify-between gap-2 rounded-lg border px-3 py-2 text-sm ${
                run.run_id === activeRunId ? "border-indigo-500 bg-indigo-950/40" : "border-slate-800"
              }`}
            >
              <div className="min-w-0">
                <div className="truncate font-medium">
                  {run.algorithm ?? "?"} on {run.dataset_name ?? "?"}
                </div>
                <div className="text-xs text-slate-400">
                  {run.task} | {headline(run)} |{" "}
                  {run.started_at_ms ? new Date(run.started_at_ms).toLocaleString() : "-"}
                </div>
              </div>
              <div className="flex shrink-0 gap-1">
                <button
                  onClick={() => onView(run.run_id)}
                  className="rounded-lg border border-slate-700 px-2 py-1 text-xs hover:bg-slate-800"
                >
                  View
                </button>
                <button
                  onClick={() => onDelete(run)}
                  aria-label={`Delete experiment ${run.name ?? run.run_id}`}
                  className="rounded-lg border border-slate-700 px-2 py-1 text-xs hover:bg-slate-800"
                >
                  Delete
                </button>
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}