"use client";

import { ConfusionMatrix, MetricGrid, fmt } from "@/components/mllab/Charts";
import { FINISHED } from "@/lib/dlTypes";
import type { JobSummary, TrainResult } from "@/lib/dlTypes";
import { LineChart } from "./Charts";

interface Props {
  job: JobSummary;
  result: TrainResult | null;
  onCancel: () => void;
}

function metricItems(task: string, m: Record<string, number>) {
  if (task === "classification") {
    return [
      { label: "Validation accuracy", value: fmt(m.accuracy), hint: `baseline ${fmt(m.baseline_accuracy)}` },
      { label: "Train accuracy", value: fmt(m.train_accuracy), hint: "a big gap to validation means overfitting" },
    ];
  }
  return [
    { label: "RMSE", value: fmt(m.rmse), hint: `baseline ${fmt(m.baseline_rmse)}` },
    { label: "MAE", value: fmt(m.mae) },
    { label: "R2", value: fmt(m.r2), hint: `train ${fmt(m.train_r2)}` },
  ];
}

export default function JobView({ job, result, onCancel }: Props) {
  const active = !FINISHED.includes(job.status);
  const percent = job.epochs > 0 ? Math.min(100, (job.epochs_done / job.epochs) * 100) : 0;
  const metricName = job.task === "classification" ? "accuracy" : "RMSE";
  const history = job.history;

  return (
    <section aria-label="Training job" className="flex flex-col gap-3 rounded-lg border border-slate-700 p-3">
      <div aria-live="polite" className="flex flex-wrap items-center justify-between gap-2 text-sm">
        <div>
          <span className="font-semibold">{job.arch.toUpperCase()}</span> on{" "}
          {job.source?.dataset_name ?? job.dataset}:{" "}
          <span className="text-slate-300">{job.status}</span>
          {job.status === "queued" ? <span className="text-slate-500"> (waiting for its turn)</span> : null}
          {job.cancel_requested && active ? (
            <span className="text-amber-300"> (cancel requested, stopping before the next batch...)</span>
          ) : null}
          {job.status === "failed" ? <span className="text-red-300"> - {job.error}</span> : null}
          {job.tracking_error ? <span className="text-amber-300"> - {job.tracking_error}</span> : null}
        </div>
        {active && !job.cancel_requested ? (
          <button
            onClick={onCancel}
            className="rounded-lg border border-slate-700 px-3 py-1 text-xs hover:bg-slate-800"
          >
            Cancel
          </button>
        ) : null}
      </div>

      <div>
        <div className="mb-1 flex justify-between text-xs text-slate-400">
          <span>
            Epoch {job.epochs_done} of {job.epochs}
          </span>
          <span>{Math.round(percent)}%</span>
        </div>
        <div
          role="progressbar"
          aria-valuemin={0}
          aria-valuemax={job.epochs}
          aria-valuenow={job.epochs_done}
          className="h-2 rounded bg-slate-800"
        >
          <div className="h-2 rounded bg-indigo-500" style={{ width: `${percent}%` }} />
        </div>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <LineChart
          title="Loss"
          series={[
            { label: "train", color: "#818cf8", values: history.map((r) => r.train_loss) },
            { label: "validation", color: "#fbbf24", values: history.map((r) => r.val_loss) },
          ]}
        />
        <LineChart
          title={`${metricName[0].toUpperCase()}${metricName.slice(1)}`}
          series={[
            { label: "train", color: "#34d399", values: history.map((r) => r.train_metric) },
            { label: "validation", color: "#fb7185", values: history.map((r) => r.val_metric) },
          ]}
        />
      </div>

      {result ? (
        <div className="flex flex-col gap-3">
          <MetricGrid
            items={[
              ...metricItems(result.task, result.metrics),
              { label: "Weights", value: result.model.parameters.toLocaleString(), hint: `best epoch ${result.best_epoch}` },
              {
                label: "Rows",
                value: `${result.dataset.n_train} / ${result.dataset.n_val}`,
                hint: "train / validation",
              },
            ]}
          />

          <div>
            <h3 className="mb-1 text-xs font-semibold text-slate-300">Benchmark (this run, this laptop)</h3>
            <MetricGrid
              items={[
                { label: "Training time", value: `${fmt(result.train_seconds, 2)} s`, hint: `${result.resources.threads ?? "?"} threads` },
                {
                  label: "Peak RAM",
                  value: result.resources.available ? `${fmt(result.resources.peak_rss_mb, 1)} MB` : "-",
                  hint: result.resources.available
                    ? `process total, started at ${fmt(result.resources.start_rss_mb, 1)} MB`
                    : "psutil is not installed",
                },
                {
                  label: "CPU",
                  value: result.resources.available ? `${fmt(result.resources.avg_cpu_percent, 1)} %` : "-",
                  hint: `of ${result.resources.cpu_cores} logical cores, peak ${fmt(result.resources.peak_cpu_percent, 1)} %`,
                },
              ]}
            />
          </div>

          {result.notes.length > 0 ? (
            <ul className="flex flex-col gap-1 text-xs text-amber-300">
              {result.notes.map((note) => (
                <li key={note}>- {note}</li>
              ))}
            </ul>
          ) : null}

          {result.confusion_matrix && result.class_names ? (
            <ConfusionMatrix labels={result.class_names} matrix={result.confusion_matrix} />
          ) : null}
        </div>
      ) : null}
    </section>
  );
}