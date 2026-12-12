"use client";

import { useCallback, useEffect, useState } from "react";
import {
  cancelJob,
  deleteRun,
  fetchJob,
  fetchJobResult,
  fetchMlStatus,
  fetchRun,
  listDatasets,
  listRuns,
  previewPreprocess,
  submitJob,
} from "@/lib/mlLabApi";
import { FINISHED } from "@/lib/mlLabTypes";
import type {
  DatasetMeta,
  JobSummary,
  MlStatus,
  MlTask,
  PreprocessSettings,
  PreviewResult,
  RunSummary,
  TrainResult,
  TrainingSettings,
} from "@/lib/mlLabTypes";
import DatasetPanel from "./mllab/DatasetPanel";
import HistoryPanel from "./mllab/HistoryPanel";
import ResultView from "./mllab/ResultView";
import SettingsPanel from "./mllab/SettingsPanel";
import { defaultPreprocess, defaultTraining } from "./mllab/defaults";
import { errorText } from "./mllab/errors";

const POLL_MS = 1500;

interface Props {
  token: string;
  onAuthExpired: () => void;
}

export default function MlLabPanel({ token, onAuthExpired }: Props) {
  const [status, setStatus] = useState<MlStatus | null>(null);
  const [datasets, setDatasets] = useState<DatasetMeta[]>([]);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [preprocess, setPreprocess] = useState<PreprocessSettings | null>(null);
  const [training, setTraining] = useState<TrainingSettings | null>(null);
  const [preview, setPreview] = useState<PreviewResult | null>(null);
  const [previewing, setPreviewing] = useState(false);
  const [job, setJob] = useState<JobSummary | null>(null);
  const [result, setResult] = useState<TrainResult | null>(null);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const showError = useCallback((message: string) => setError(message || null), []);

  const refreshRuns = useCallback(async () => {
    try {
      setRuns(await listRuns(token));
    } catch (err) {
      setError(errorText(err, onAuthExpired) || null);
    }
  }, [token, onAuthExpired]);

  // First load: limits and choices, datasets and history
  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const [loadedStatus, loadedDatasets, loadedRuns] = await Promise.all([
          fetchMlStatus(token),
          listDatasets(token),
          listRuns(token),
        ]);
        if (!cancelled) {
          setStatus(loadedStatus);
          setDatasets(loadedDatasets);
          setRuns(loadedRuns);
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

  // Follow the running job. Polling needs no WebSocket and survives a page reload of this tab.
  const activeJobId = job && !FINISHED.includes(job.status) ? job.id : null;
  useEffect(() => {
    if (!activeJobId) {
      return;
    }
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    async function tick() {
      try {
        const next = await fetchJob(token, activeJobId as string);
        if (stopped) {
          return;
        }
        if (next.status === "succeeded") {
          const finished = await fetchJobResult(token, next.id);
          if (stopped) {
            return;
          }
          setResult(finished.result);
          setActiveRunId(finished.job.run_id);
          setJob(finished.job);
          void refreshRuns();
          return;
        }
        setJob(next);
        if (!FINISHED.includes(next.status)) {
          timer = setTimeout(() => void tick(), POLL_MS);
        }
      } catch (err) {
        if (!stopped) {
          setError(errorText(err, onAuthExpired) || null);
        }
      }
    }

    timer = setTimeout(() => void tick(), POLL_MS / 2);
    return () => {
      stopped = true;
      if (timer) {
        clearTimeout(timer);
      }
    };
  }, [activeJobId, token, onAuthExpired, refreshRuns]);

  const selected = datasets.find((d) => d.id === selectedId) ?? null;

  function resetOutputs() {
    setPreview(null);
    setResult(null);
    setActiveRunId(null);
    setError(null);
  }

  // "list" is passed by handleUploaded: state set a moment ago is not in "datasets" yet
  function handleSelect(id: string | null, list: DatasetMeta[] = datasets) {
    setSelectedId(id);
    resetOutputs();
    const dataset = list.find((d) => d.id === id);
    if (dataset && status) {
      const task: MlTask = "classification";
      setPreprocess(defaultPreprocess(task, dataset.profile.column_info));
      setTraining(defaultTraining(status, task));
    }
  }

  function handleUploaded(meta: DatasetMeta) {
    const next = [meta, ...datasets];
    setDatasets(next);
    handleSelect(meta.id, next);
  }

  function handleDeleted(id: string) {
    setDatasets((current) => current.filter((d) => d.id !== id));
    if (id === selectedId) {
      setSelectedId(null);
      resetOutputs();
    }
  }

  function handleTask(task: MlTask) {
    if (!selected || !status) {
      return;
    }
    setPreprocess(defaultPreprocess(task, selected.profile.column_info));
    setTraining(defaultTraining(status, task));
    setPreview(null);
  }

  async function handlePreview() {
    if (!selected || !preprocess) {
      return;
    }
    setPreviewing(true);
    setError(null);
    try {
      setPreview(await previewPreprocess(token, selected.id, preprocess));
    } catch (err) {
      setPreview(null);
      setError(errorText(err, onAuthExpired) || null);
    } finally {
      setPreviewing(false);
    }
  }

  async function handleTrain() {
    if (!selected || !preprocess || !training) {
      return;
    }
    setError(null);
    setResult(null);
    setActiveRunId(null);
    try {
      setJob(await submitJob(token, selected.id, preprocess, training));
    } catch (err) {
      setError(errorText(err, onAuthExpired) || null);
    }
  }

  async function handleCancel() {
    if (!job) {
      return;
    }
    try {
      setJob(await cancelJob(token, job.id));
    } catch (err) {
      setError(errorText(err, onAuthExpired) || null);
    }
  }

  async function handleViewRun(runId: string) {
    setError(null);
    try {
      const run = await fetchRun(token, runId);
      if (run.result) {
        setResult(run.result);
        setActiveRunId(runId);
      } else {
        setError("This experiment has no stored result file.");
      }
    } catch (err) {
      setError(errorText(err, onAuthExpired) || null);
    }
  }

  async function handleDeleteRun(run: RunSummary) {
    if (!window.confirm("Delete this experiment from the history?")) {
      return;
    }
    try {
      await deleteRun(token, run.run_id);
      setRuns((current) => current.filter((r) => r.run_id !== run.run_id));
      if (run.run_id === activeRunId) {
        setResult(null);
        setActiveRunId(null);
      }
    } catch (err) {
      setError(errorText(err, onAuthExpired) || null);
    }
  }

  const busy = activeJobId !== null;

  return (
    <div className="flex flex-col gap-4">
      {error ? (
        <p role="alert" className="rounded-lg border border-red-900 bg-red-950/40 p-3 text-sm text-red-200">
          {error}
        </p>
      ) : null}

      {!status ? (
        <p className="text-sm text-slate-400">Loading ML Lab...</p>
      ) : (
        <>
          <DatasetPanel
            token={token}
            status={status}
            datasets={datasets}
            selectedId={selectedId}
            onSelect={handleSelect}
            onUploaded={handleUploaded}
            onDeleted={handleDeleted}
            onError={showError}
            onAuthExpired={onAuthExpired}
          />

          {selected && preprocess && training ? (
            <SettingsPanel
              status={status}
              dataset={selected}
              preprocess={preprocess}
              training={training}
              onPreprocess={setPreprocess}
              onTraining={setTraining}
              onTask={handleTask}
              preview={preview}
              previewing={previewing}
              busy={busy}
              onPreview={() => void handlePreview()}
              onTrain={() => void handleTrain()}
            />
          ) : null}

          {job ? (
            <section aria-label="Training job" aria-live="polite" className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-700 p-3 text-sm">
              <div>
                <span className="font-semibold">{job.algorithm}</span> on {job.dataset_name}:{" "}
                <span className="text-slate-300">{job.status}</span>
                {job.status === "queued" ? (
                  <span className="text-slate-500"> (waiting for its turn)</span>
                ) : null}
                {job.status === "running" && !job.cancel_requested ? (
                  <span className="text-slate-500"> (a running job cannot be stopped, cancel only drops its result)</span>
                ) : null}
                {job.cancel_requested && job.status === "running" ? (
                  <span className="text-amber-300"> (cancel requested, finishing...)</span>
                ) : null}
                {job.status === "failed" ? <span className="text-red-300"> - {job.error}</span> : null}
                {job.tracking_error ? <span className="text-amber-300"> - {job.tracking_error}</span> : null}
              </div>
              {busy && !job.cancel_requested ? (
                <button
                  onClick={() => void handleCancel()}
                  className="rounded-lg border border-slate-700 px-3 py-1 text-xs hover:bg-slate-800"
                >
                  Cancel
                </button>
              ) : null}
            </section>
          ) : null}

          {result ? (
            <div className="rounded-lg border border-slate-700 p-3">
              <h2 className="mb-2 text-sm font-semibold">3. Result</h2>
              <ResultView result={result} />
            </div>
          ) : null}

          <HistoryPanel
            runs={runs}
            activeRunId={activeRunId}
            onView={(runId) => void handleViewRun(runId)}
            onDelete={(run) => void handleDeleteRun(run)}
          />
        </>
      )}
    </div>
  );
}