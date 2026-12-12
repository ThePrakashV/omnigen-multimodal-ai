"use client";

import { useEffect, useState } from "react";
import { benchmarkPretrained, inspectPretrained, listPretrained } from "@/lib/dlExtraApi";
import type {
  PretrainedBenchmark,
  PretrainedInspect,
  PretrainedModel,
  TensorInfo,
} from "@/lib/dlExtraTypes";
import { MetricGrid, fmt } from "@/components/mllab/Charts";
import { errorText, formatBytes } from "@/components/mllab/errors";

interface Props {
  token: string;
  onAuthExpired: () => void;
}

function shapeText(shape: (number | null)[] | null): string {
  return shape === null ? "unknown" : shape.map((d) => (d === null ? "N" : String(d))).join(" x ");
}

function tensors(items: TensorInfo[] | undefined): string {
  return (items ?? []).map((t) => `${t.name} (${t.type}, ${shapeText(t.shape)})`).join("; ") || "-";
}

export default function PretrainedPanel({ token, onAuthExpired }: Props) {
  const [models, setModels] = useState<PretrainedModel[] | null>(null);
  const [inspected, setInspected] = useState<PretrainedInspect | null>(null);
  const [bench, setBench] = useState<PretrainedBenchmark | null>(null);
  const [runs, setRuns] = useState("10");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const loaded = await listPretrained(token);
        if (!cancelled) {
          setModels(loaded);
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
  }, [token, onAuthExpired]);

  async function run(action: () => Promise<void>) {
    setBusy(true);
    setError(null);
    try {
      await action();
    } catch (err) {
      setError(errorText(err, onAuthExpired) || null);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section aria-label="Pretrained models" className="flex flex-col gap-3 rounded-lg border border-slate-700 p-3">
      <h2 className="text-sm font-semibold">Pretrained models on this computer</h2>
      <p className="text-xs text-slate-500">
        ONNX files in the models folder can be inspected and timed. PyTorch .pt files are Python pickles that can run
        code, so they are only listed, never opened. Export a network from the studio and copy its model.onnx into the
        models folder to see it here.
      </p>
      {error ? (
        <p role="alert" className="text-xs text-red-300">
          {error}
        </p>
      ) : null}
      {models === null ? <p className="text-xs text-slate-400">Loading...</p> : null}
      {models !== null && models.length === 0 ? (
        <p className="text-xs text-slate-400">No .onnx or .pt file in the models folder.</p>
      ) : null}

      <label className="flex items-center gap-2 text-xs text-slate-300">
        Benchmark runs
        <input
          value={runs}
          onChange={(e) => setRuns(e.target.value)}
          className="w-16 rounded border border-slate-700 bg-slate-900 px-1 py-0.5"
        />
      </label>

      <ul className="flex flex-col gap-1">
        {(models ?? []).map((model) => (
          <li
            key={model.name}
            className="flex flex-wrap items-center justify-between gap-2 rounded border border-slate-800 px-2 py-1 text-xs"
          >
            <span>
              <b>{model.name}</b> - {model.kind === "onnx" ? "ONNX" : "PyTorch pickle"} - {formatBytes(model.size_bytes)}
            </span>
            <span className="flex gap-2">
              <button
                disabled={busy}
                onClick={() =>
                  void run(async () => {
                    setBench(null);
                    setInspected(await inspectPretrained(token, model.name));
                  })
                }
                className="rounded border border-slate-700 px-2 py-0.5 hover:bg-slate-800 disabled:opacity-40"
              >
                Inspect
              </button>
              <button
                disabled={busy || model.kind !== "onnx"}
                onClick={() =>
                  void run(async () => {
                    const count = Number(runs);
                    if (!Number.isInteger(count) || count < 1 || count > 50) {
                      throw new Error("Benchmark runs must be a whole number from 1 to 50.");
                    }
                    setBench(await benchmarkPretrained(token, model.name, count));
                  })
                }
                className="rounded border border-slate-700 px-2 py-0.5 hover:bg-slate-800 disabled:opacity-40"
              >
                Benchmark
              </button>
            </span>
          </li>
        ))}
      </ul>

      {inspected ? (
        <div aria-label="Inspection" className="flex flex-col gap-1 rounded border border-slate-800 p-2 text-xs">
          <p className="font-semibold">{inspected.name}</p>
          {inspected.inspected ? (
            <>
              <p>Inputs: {tensors(inspected.inputs)}</p>
              <p>Outputs: {tensors(inspected.outputs)}</p>
              <p>
                {inspected.nodes} nodes, {(inspected.parameters ?? 0).toLocaleString()} weights, opset {inspected.opset ?? "?"}
                {inspected.producer ? `, made by ${inspected.producer}` : ""}
              </p>
              <p className="text-slate-400">
                Operators:{" "}
                {Object.entries(inspected.operators ?? {})
                  .map(([name, count]) => `${name} x${count}`)
                  .join(", ")}
              </p>
            </>
          ) : (
            <p className="text-amber-300">{inspected.reason}</p>
          )}
        </div>
      ) : null}

      {bench ? (
        <div aria-label="Benchmark" className="flex flex-col gap-2 rounded border border-slate-800 p-2">
          <p className="text-xs font-semibold">
            {bench.name}: {bench.runs} runs, input {bench.input_shapes.map((s) => s.join("x")).join(", ")}
          </p>
          <MetricGrid
            items={[
              { label: "Mean", value: `${fmt(bench.mean_ms, 2)} ms`, hint: `median ${fmt(bench.median_ms, 2)} ms` },
              { label: "Slowest 5 %", value: `${fmt(bench.p95_ms, 2)} ms`, hint: `max ${fmt(bench.max_ms, 2)} ms` },
              { label: "Per second", value: fmt(bench.per_second, 1), hint: `load + warm-up ${fmt(bench.load_and_warmup_ms, 1)} ms` },
              {
                label: "Peak RAM",
                value: bench.resources.available ? `${fmt(bench.resources.peak_rss_mb, 1)} MB` : "-",
                hint: bench.resources.available ? `CPU ${fmt(bench.resources.avg_cpu_percent, 1)} %` : "psutil is not installed",
              },
            ]}
          />
          <p className="text-xs text-slate-500">{bench.note}</p>
        </div>
      ) : null}
    </section>
  );
}