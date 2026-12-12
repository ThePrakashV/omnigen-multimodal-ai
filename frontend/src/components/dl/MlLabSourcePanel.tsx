"use client";

import { useEffect, useState } from "react";
import { submitMlLabJob } from "@/lib/dlExtraApi";
import type { DlStatus, DlTask, JobSummary } from "@/lib/dlTypes";
import { listDatasets } from "@/lib/mlLabApi";
import type { DatasetMeta } from "@/lib/mlLabTypes";
import { defaultPreprocess } from "@/components/mllab/defaults";
import { errorText } from "@/components/mllab/errors";

interface Props {
  token: string;
  status: DlStatus;
  busy: boolean;
  onSubmitted: (job: JobSummary) => void;
  onAuthExpired: () => void;
}

const INPUT = "rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-sm text-slate-100";

function whole(text: string): number | null {
  const value = Number(text.trim());
  return text.trim() !== "" && Number.isInteger(value) ? value : null;
}

export default function MlLabSourcePanel({ token, status, busy, onSubmitted, onAuthExpired }: Props) {
  const defaults = status.model_defaults.ann;
  const [datasets, setDatasets] = useState<DatasetMeta[] | null>(null);
  const [datasetId, setDatasetId] = useState("");
  const [task, setTask] = useState<DlTask>("classification");
  const [target, setTarget] = useState("");
  const [hiddenSizes, setHiddenSizes] = useState((defaults.hidden_sizes ?? [32, 16]).join(", "));
  const [epochs, setEpochs] = useState(String(status.training.defaults.epochs));
  const [batchSize, setBatchSize] = useState(String(status.training.defaults.batch_size));
  const [learningRate, setLearningRate] = useState(String(status.training.defaults.learning_rate));
  const [seed, setSeed] = useState(String(status.training.defaults.seed));
  const [testSize, setTestSize] = useState("0.2");
  const [problem, setProblem] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const loaded = await listDatasets(token);
        if (!cancelled) {
          setDatasets(loaded);
          setDatasetId(loaded[0]?.id ?? "");
        }
      } catch (err) {
        if (!cancelled) {
          setProblem(errorText(err, onAuthExpired) || null);
        }
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, [token, onAuthExpired]);

  const chosen = (datasets ?? []).find((d) => d.id === datasetId) ?? null;
  const columns = chosen?.profile.column_info ?? [];
  // a regression target must be a numeric column
  const targets = task === "regression" ? columns.filter((c) => c.kind === "numeric") : columns;
  const preprocess = chosen ? defaultPreprocess(task, columns) : null;
  const targetName = targets.some((c) => c.name === target) ? target : (preprocess?.target ?? "");

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault();
    if (!chosen || !preprocess || !targetName) {
      setProblem("Choose a table and a target column.");
      return;
    }
    const sizes = hiddenSizes.split(",").map((p) => whole(p));
    const epochCount = whole(epochs);
    const batch = whole(batchSize);
    const seedValue = whole(seed);
    const rate = Number(learningRate);
    const test = Number(testSize);
    if (
      sizes.length === 0 ||
      sizes.some((s) => s === null) ||
      epochCount === null ||
      batch === null ||
      seedValue === null ||
      !Number.isFinite(rate) ||
      !Number.isFinite(test)
    ) {
      setProblem("Hidden sizes, epochs, batch size and seed must be whole numbers. Learning rate and test size must be numbers.");
      return;
    }
    setProblem(null);
    try {
      const job = await submitMlLabJob(token, {
        dataset_id: chosen.id,
        preprocess: { ...preprocess, target: targetName },
        model: { arch: "ann", task, dropout: 0, hidden_sizes: sizes as number[], activation: "relu" },
        training: { epochs: epochCount, batch_size: batch, learning_rate: rate, optimizer: "adam", seed: seedValue },
        test_size: test,
        random_state: 42,
      });
      onSubmitted(job);
    } catch (err) {
      setProblem(errorText(err, onAuthExpired) || null);
    }
  }

  if (datasets !== null && datasets.length === 0) {
    return (
      <p className="rounded-lg border border-slate-700 p-3 text-sm text-slate-400">
        No table in the ML Lab yet. Upload a CSV file on the ML Lab page first, then come back here.
      </p>
    );
  }

  return (
    <form
      onSubmit={(e) => void handleSubmit(e)}
      aria-label="ML Lab table"
      className="flex flex-col gap-3 rounded-lg border border-slate-700 p-3"
    >
      <h2 className="text-sm font-semibold">Train the ANN on a table from the ML Lab</h2>
      <p className="text-xs text-slate-500">
        The table is cleaned and split exactly like in the ML Lab, so the ANN and the scikit-learn models see the same
        rows. Afterwards you can compare them.
      </p>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <label className="flex flex-col gap-1 text-xs text-slate-300">
          <span>Table</span>
          <select value={datasetId} onChange={(e) => setDatasetId(e.target.value)} className={INPUT}>
            {(datasets ?? []).map((d) => (
              <option key={d.id} value={d.id}>
                {d.name} ({d.profile.rows} rows)
              </option>
            ))}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-xs text-slate-300">
          <span>Task</span>
          <select value={task} onChange={(e) => setTask(e.target.value as DlTask)} className={INPUT}>
            <option value="classification">classification</option>
            <option value="regression">regression</option>
          </select>
        </label>
        <label className="flex flex-col gap-1 text-xs text-slate-300">
          <span>Target column</span>
          <select value={targetName} onChange={(e) => setTarget(e.target.value)} className={INPUT}>
            {targets.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name} ({c.kind})
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <label className="flex flex-col gap-1 text-xs text-slate-300">
          <span>Hidden sizes</span>
          <input value={hiddenSizes} onChange={(e) => setHiddenSizes(e.target.value)} className={INPUT} />
        </label>
        <label className="flex flex-col gap-1 text-xs text-slate-300">
          <span>Epochs</span>
          <input value={epochs} onChange={(e) => setEpochs(e.target.value)} className={INPUT} />
        </label>
        <label className="flex flex-col gap-1 text-xs text-slate-300">
          <span>Batch size</span>
          <input value={batchSize} onChange={(e) => setBatchSize(e.target.value)} className={INPUT} />
        </label>
        <label className="flex flex-col gap-1 text-xs text-slate-300">
          <span>Learning rate</span>
          <input value={learningRate} onChange={(e) => setLearningRate(e.target.value)} className={INPUT} />
        </label>
        <label className="flex flex-col gap-1 text-xs text-slate-300">
          <span>Test size</span>
          <input value={testSize} onChange={(e) => setTestSize(e.target.value)} className={INPUT} />
        </label>
        <label className="flex flex-col gap-1 text-xs text-slate-300">
          <span>Seed</span>
          <input value={seed} onChange={(e) => setSeed(e.target.value)} className={INPUT} />
        </label>
      </div>
      {problem ? (
        <p role="alert" className="text-xs text-amber-300">
          {problem}
        </p>
      ) : null}
      <div className="flex justify-end">
        <button
          type="submit"
          disabled={busy || !chosen}
          className="rounded-lg border border-indigo-500 bg-indigo-950 px-4 py-1 text-sm hover:bg-indigo-900 disabled:opacity-50"
        >
          {busy ? "A job is running..." : "Train on this table"}
        </button>
      </div>
    </form>
  );
}