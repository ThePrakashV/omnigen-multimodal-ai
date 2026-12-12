"use client";

import { useEffect, useState } from "react";
import { compareJob } from "@/lib/dlExtraApi";
import type { Comparison } from "@/lib/dlExtraTypes";
import type { DlTask } from "@/lib/dlTypes";
import { fetchMlStatus } from "@/lib/mlLabApi";
import { fmt } from "@/components/mllab/Charts";
import { errorText } from "@/components/mllab/errors";

interface Props {
  token: string;
  jobId: string;
  task: DlTask;
  onAuthExpired: () => void;
}

const COLUMNS: Record<DlTask, { key: string; label: string }[]> = {
  classification: [
    { key: "accuracy", label: "Accuracy" },
    { key: "train_accuracy", label: "Train acc." },
    { key: "baseline_accuracy", label: "Baseline" },
  ],
  regression: [
    { key: "rmse", label: "RMSE" },
    { key: "mae", label: "MAE" },
    { key: "r2", label: "R2" },
    { key: "baseline_rmse", label: "Baseline RMSE" },
  ],
};

const MAX_PICK = 3;

// The parent gives this component a key = job id, so a new job starts with a clean state.
export default function ComparePanel({ token, jobId, task, onAuthExpired }: Props) {
  const [available, setAvailable] = useState<string[]>([]);
  const [picked, setPicked] = useState<string[]>([]);
  const [result, setResult] = useState<Comparison | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const status = await fetchMlStatus(token);
        if (cancelled) {
          return;
        }
        const names = Object.keys(status.algorithms[task] ?? {});
        setAvailable(names);
        setPicked(names.slice(0, 2));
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
  }, [token, task, onAuthExpired]);

  function toggle(name: string) {
    setPicked((current) =>
      current.includes(name)
        ? current.filter((item) => item !== name)
        : current.length < MAX_PICK
          ? [...current, name]
          : current,
    );
  }

  async function run() {
    setBusy(true);
    setError(null);
    try {
      setResult(await compareJob(token, jobId, picked));
    } catch (err) {
      setError(errorText(err, onAuthExpired) || null);
    } finally {
      setBusy(false);
    }
  }

  const columns = COLUMNS[task];

  return (
    <section aria-label="Compare" className="flex flex-col gap-2 rounded-lg border border-slate-700 p-3">
      <h3 className="text-sm font-semibold">Compare with ML Lab models (same rows)</h3>
      <div className="flex flex-wrap items-center gap-3 text-xs">
        {available.map((name) => (
          <label key={name} className="flex items-center gap-1">
            <input
              type="checkbox"
              checked={picked.includes(name)}
              onChange={() => toggle(name)}
              disabled={!picked.includes(name) && picked.length >= MAX_PICK}
            />
            {name}
          </label>
        ))}
        <button
          disabled={busy || picked.length === 0}
          onClick={() => void run()}
          className="rounded-lg border border-indigo-500 bg-indigo-950 px-3 py-1 hover:bg-indigo-900 disabled:opacity-50"
        >
          {busy ? "Comparing..." : "Compare"}
        </button>
      </div>
      <p className="text-xs text-slate-500">Pick up to {MAX_PICK}. Each model is trained again by the ML Lab (a few seconds).</p>

      {error ? (
        <p role="alert" className="text-xs text-red-300">
          {error}
        </p>
      ) : null}

      {result ? (
        <div className="flex flex-col gap-2">
          <p className={`text-xs ${result.same_split ? "text-emerald-300" : "text-amber-300"}`}>
            {result.same_split
              ? `Same split confirmed: ${result.split.test_rows} test rows for every model (test size ${result.split.test_size}, seed ${result.split.random_state}).`
              : "The models may not have seen the same rows. Do not trust this table."}
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="text-slate-400">
                <tr>
                  <th className="py-1 pr-3">Model</th>
                  {columns.map((c) => (
                    <th key={c.key} className="py-1 pr-3">
                      {c.label}
                    </th>
                  ))}
                  <th className="py-1 pr-3">Time (s)</th>
                </tr>
              </thead>
              <tbody>
                {result.models.map((row) => (
                  <tr
                    key={row.model}
                    className={row.model === result.best_by_primary_metric ? "bg-emerald-950/40" : ""}
                  >
                    <td className="py-1 pr-3">
                      {row.model === "ann" ? "ANN (studio)" : row.model}
                      {row.model === result.best_by_primary_metric ? " (best)" : ""}
                    </td>
                    {columns.map((c) => (
                      <td key={c.key} className="py-1 pr-3">
                        {fmt(row.metrics[c.key])}
                      </td>
                    ))}
                    <td className="py-1 pr-3">{fmt(row.train_seconds, 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <ul className="flex flex-col gap-1 text-xs text-slate-400">
            {result.notes.map((note) => (
              <li key={note}>- {note}</li>
            ))}
          </ul>
        </div>
      ) : null}
    </section>
  );
}