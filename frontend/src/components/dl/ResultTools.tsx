"use client";

import type { JobSummary } from "@/lib/dlTypes";
import AttentionPanel from "./AttentionPanel";
import ComparePanel from "./ComparePanel";
import ExportPanel from "./ExportPanel";

interface Props {
  token: string;
  job: JobSummary;
  onAuthExpired: () => void;
}

// What can be done with a finished job: export it, look inside a transformer, compare with the ML Lab.
export default function ResultTools({ token, job, onAuthExpired }: Props) {
  if (job.status !== "succeeded") {
    return null;
  }
  return (
    <div className="flex flex-col gap-3">
      <ExportPanel key={`export-${job.id}`} token={token} jobId={job.id} onAuthExpired={onAuthExpired} />
      {job.arch === "transformer" ? (
        <AttentionPanel key={`attention-${job.id}`} token={token} jobId={job.id} onAuthExpired={onAuthExpired} />
      ) : null}
      {job.source ? (
        <ComparePanel
          key={`compare-${job.id}`}
          token={token}
          jobId={job.id}
          task={job.task}
          onAuthExpired={onAuthExpired}
        />
      ) : null}
    </div>
  );
}