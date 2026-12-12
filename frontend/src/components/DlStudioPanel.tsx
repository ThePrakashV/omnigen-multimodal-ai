"use client";

import { useCallback, useEffect, useState } from "react";
import {
  cancelDlJob,
  fetchDlJob,
  fetchDlResult,
  fetchDlStatus,
  listDlJobs,
  submitDlJob,
} from "@/lib/dlApi";
import { FINISHED } from "@/lib/dlTypes";
import type {
  DlStatus,
  JobSummary,
  ModelSettings,
  TrainResult,
  TrainingSettings,
} from "@/lib/dlTypes";
import HistoryPanel from "./dl/HistoryPanel";
import JobView from "./dl/JobView";
import MlLabSourcePanel from "./dl/MlLabSourcePanel";
import ModelBuilder from "./dl/ModelBuilder";
import PretrainedPanel from "./dl/PretrainedPanel";
import ResultTools from "./dl/ResultTools";
import { errorText } from "./mllab/errors";

// Epochs of the small networks last about 0.2 s, so poll quickly to see the curve grow.
const POLL_MS = 800;

type Tab = "train" | "mllab" | "pretrained" | "history";

const TABS: { id: Tab; label: string }[] = [
  { id: "train", label: "Train" },
  { id: "mllab", label: "ML Lab table" },
  { id: "pretrained", label: "Pretrained models" },
  { id: "history", label: "History" },
];

interface Props {
  token: string;
  onAuthExpired: () => void;
}

export default function DlStudioPanel({ token, onAuthExpired }: Props) {
  const [status, setStatus] = useState<DlStatus | null>(null);
  const [job, setJob] = useState<JobSummary | null>(null);
  const [result, setResult] = useState<TrainResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("train");
  const [refreshKey, setRefreshKey] = useState(0);

  // First load: limits and choices, and the newest job (so a running job survives a page reload)
  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const [loadedStatus, jobs] = await Promise.all([fetchDlStatus(token), listDlJobs(token)]);
        if (cancelled) {
          return;
        }
        setStatus(loadedStatus);
        const newest = jobs[0];
        if (newest && !FINISHED.includes(newest.status)) {
          setJob(newest);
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

  // Follow the job: the backend keeps the epochs finished so far, so polling shows the live curve.
  const activeJobId = job && !FINISHED.includes(job.status) ? job.id : null;
  useEffect(() => {
    if (!activeJobId) {
      return;
    }
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    async function tick() {
      try {
        const next = await fetchDlJob(token, activeJobId as string);
        if (stopped) {
          return;
        }
        if (next.status === "succeeded") {
          const finished = await fetchDlResult(token, next.id);
          if (stopped) {
            return;
          }
          setResult(finished.result);
          setJob(finished.job);
          setRefreshKey((key) => key + 1); // the History tab reloads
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
  }, [activeJobId, token, onAuthExpired]);

  const handleTrain = useCallback(
    async (model: ModelSettings, training: TrainingSettings) => {
      setError(null);
      setResult(null);
      try {
        setJob(await submitDlJob(token, model, training));
      } catch (err) {
        setError(errorText(err, onAuthExpired) || null);
      }
    },
    [token, onAuthExpired],
  );

  // A job that was queued from the ML Lab tab is followed exactly like any other job.
  const handleSubmitted = useCallback((next: JobSummary) => {
    setError(null);
    setResult(null);
    setJob(next);
  }, []);

  async function handleCancel() {
    if (!job) {
      return;
    }
    try {
      setJob(await cancelDlJob(token, job.id));
    } catch (err) {
      setError(errorText(err, onAuthExpired) || null);
    }
  }

  const busy = activeJobId !== null;
  const showJob = tab === "train" || tab === "mllab";

  return (
    <div className="flex flex-col gap-4">
      {error ? (
        <p role="alert" className="rounded-lg border border-red-900 bg-red-950/40 p-3 text-sm text-red-200">
          {error}
        </p>
      ) : null}

      {!status ? (
        <p className="text-sm text-slate-400">Loading Deep Learning Studio...</p>
      ) : (
        <>
          <div role="tablist" aria-label="Studio sections" className="flex flex-wrap gap-2">
            {TABS.map((item) => (
              <button
                key={item.id}
                role="tab"
                aria-selected={tab === item.id}
                onClick={() => setTab(item.id)}
                className={`rounded-lg border px-3 py-1 text-sm ${
                  tab === item.id
                    ? "border-indigo-500 bg-indigo-950 text-indigo-200"
                    : "border-slate-700 hover:bg-slate-800"
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>

          {/* every section stays mounted, so typed settings survive a tab change */}
          <div hidden={tab !== "train"}>
            <ModelBuilder status={status} busy={busy} onTrain={(m, t) => void handleTrain(m, t)} />
          </div>
          <div hidden={tab !== "mllab"}>
            <MlLabSourcePanel
              token={token}
              status={status}
              busy={busy}
              onSubmitted={handleSubmitted}
              onAuthExpired={onAuthExpired}
            />
          </div>
          <div hidden={tab !== "pretrained"}>
            <PretrainedPanel token={token} onAuthExpired={onAuthExpired} />
          </div>
          <div hidden={tab !== "history"}>
            <HistoryPanel token={token} refreshKey={refreshKey} onAuthExpired={onAuthExpired} />
          </div>

          {showJob && job ? (
            <>
              <JobView job={job} result={result} onCancel={() => void handleCancel()} />
              <ResultTools token={token} job={job} onAuthExpired={onAuthExpired} />
            </>
          ) : null}
        </>
      )}
    </div>
  );
}