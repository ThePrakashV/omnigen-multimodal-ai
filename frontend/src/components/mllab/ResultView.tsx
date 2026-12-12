"use client";

import type { TrainResult } from "@/lib/mlLabTypes";
import {
  BarList,
  ConfusionMatrix,
  Histogram,
  MetricGrid,
  Scatter,
  clusterColor,
  fmt,
} from "./Charts";

function metricItems(result: TrainResult): { label: string; value: string; hint?: string }[] {
  const m = result.metrics;
  if (result.task === "classification") {
    return [
      { label: "Accuracy", value: fmt(m.accuracy), hint: `baseline ${fmt(m.baseline_accuracy)}` },
      { label: "Balanced accuracy", value: fmt(m.balanced_accuracy) },
      { label: "F1 (weighted)", value: fmt(m.f1_weighted) },
      { label: "Precision", value: fmt(m.precision_weighted) },
      { label: "Recall", value: fmt(m.recall_weighted) },
      { label: "Train accuracy", value: fmt(m.train_accuracy), hint: "much higher = overfitting" },
    ];
  }
  if (result.task === "regression") {
    return [
      { label: "R2", value: fmt(m.r2), hint: "1 is perfect, 0 = guessing the average" },
      { label: "MAE", value: fmt(m.mae) },
      { label: "RMSE", value: fmt(m.rmse), hint: `baseline ${fmt(m.baseline_rmse)}` },
      { label: "Train R2", value: fmt(m.train_r2) },
    ];
  }
  return [
    { label: "Clusters found", value: fmt(m.n_clusters, 0) },
    { label: "Noise points", value: fmt(m.noise_points, 0) },
    { label: "Silhouette", value: fmt(m.silhouette), hint: "closer to 1 is better" },
    { label: "Davies-Bouldin", value: fmt(m.davies_bouldin), hint: "lower is better" },
    { label: "Calinski-Harabasz", value: fmt(m.calinski_harabasz), hint: "higher is better" },
  ];
}

export default function ResultView({ result }: { result: TrainResult }) {
  const { charts } = result;
  const projection = charts.projection ?? [];
  return (
    <section aria-label="Training result" className="flex flex-col gap-4">
      <div className="text-sm text-slate-300">
        <span className="font-semibold">{result.algorithm}</span> on{" "}
        {result.rows_used} of {result.rows_in} rows
        {result.split
          ? `, ${result.split.train_rows} train / ${result.split.test_rows} test (seed ${result.split.random_state})`
          : ", no test split"}
        <span className="text-slate-500"> | {result.train_seconds}s</span>
      </div>

      <MetricGrid items={metricItems(result)} />

      {result.notes.length > 0 ? (
        <ul className="flex flex-col gap-1 rounded-lg border border-amber-900 bg-amber-950/40 p-3 text-xs text-amber-200">
          {result.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      ) : null}

      {charts.confusion_matrix ? (
        <div>
          <h3 className="mb-1 text-sm font-semibold">Confusion matrix</h3>
          <ConfusionMatrix
            labels={charts.confusion_matrix.labels}
            matrix={charts.confusion_matrix.matrix}
          />
        </div>
      ) : null}

      {charts.predicted_vs_actual ? (
        <div>
          <h3 className="mb-1 text-sm font-semibold">Predicted vs actual (test rows)</h3>
          <Scatter
            label="Predicted against actual values"
            xLabel="actual"
            yLabel="predicted"
            diagonal
            points={charts.predicted_vs_actual.map((p) => ({ x: p.actual, y: p.predicted }))}
          />
        </div>
      ) : null}

      {charts.residual_histogram ? (
        <div>
          <h3 className="mb-1 text-sm font-semibold">Errors (actual minus predicted)</h3>
          <Histogram
            label="error"
            counts={charts.residual_histogram.counts}
            edges={charts.residual_histogram.edges}
          />
        </div>
      ) : null}

      {charts.cluster_sizes ? (
        <div>
          <h3 className="mb-1 text-sm font-semibold">Cluster sizes</h3>
          <BarList
            format={(v) => fmt(v, 0)}
            items={Object.entries(charts.cluster_sizes).map(([name, size]) => ({
              label: `cluster ${name}`,
              value: size,
            }))}
          />
        </div>
      ) : null}

      {projection.length > 0 ? (
        <div>
          <h3 className="mb-1 text-sm font-semibold">
            Clusters in 2D (PCA
            {charts.explained_variance
              ? `, explains ${fmt(
                  charts.explained_variance.reduce<number>((sum, v) => sum + (v ?? 0), 0) * 100,
                  1,
                )}%`
              : ""}
            )
          </h3>
          <Scatter
            label="Clusters projected to two dimensions"
            xLabel="component 1"
            yLabel="component 2"
            points={projection.map((p) => ({ x: p.x, y: p.y, color: clusterColor(p.cluster) }))}
          />
        </div>
      ) : null}

      {charts.importances ? (
        <div>
          <h3 className="mb-1 text-sm font-semibold">Feature importance ({charts.importances.kind})</h3>
          <BarList
            items={charts.importances.items.map((item) => ({
              label: item.feature,
              value: item.importance,
            }))}
          />
        </div>
      ) : null}
    </section>
  );
}