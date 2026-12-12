"use client";

import { useEffect, useState } from "react";
import { fetchDocuments } from "@/lib/api";
import { fetchExtractStatus, startExtraction, type JobStatus } from "@/lib/knowledgeApi";
import type { DocumentInfo } from "@/lib/types";
import { Section, button, field } from "./ui";

const POLL_MS = 2000;

interface Props {
  token: string;
  onChanged: () => void;
  onError: (err: unknown) => void;
}

export default function ExtractPanel({ token, onChanged, onError }: Props) {
  // "" = all memories, otherwise a document id
  const [source, setSource] = useState("");
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [starting, setStarting] = useState(false);
  const running = job?.status === "running";

  useEffect(() => {
    let cancelled = false;
    Promise.all([fetchDocuments(token), fetchExtractStatus(token)])
      .then(([docs, status]) => {
        if (cancelled) return;
        setDocuments(docs.filter((d) => d.status === "ready"));
        setJob(status);
      })
      .catch((err: unknown) => {
        if (!cancelled) onError(err);
      });
    return () => {
      cancelled = true;
    };
  }, [token, onError]);

  // The job runs in the background on the server: ask until it ends
  useEffect(() => {
    if (!running) return;
    let cancelled = false;
    const id = window.setInterval(() => {
      fetchExtractStatus(token)
        .then((status) => {
          if (cancelled) return;
          setJob(status);
          if (status.status !== "running") onChanged();
        })
        .catch((err: unknown) => {
          if (!cancelled) onError(err);
        });
    }, POLL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [token, running, onChanged, onError]);

  async function start(type: "memory" | "document", id: string | null, offset: number) {
    setStarting(true);
    try {
      setJob(await startExtraction(token, type, id, offset));
    } catch (err) {
      onError(err);
    } finally {
      setStarting(false);
    }
  }

  return (
    <Section title="Facts extract pannu (local Ollama)">
      <div className="flex flex-wrap items-center gap-2">
        <select
          aria-label="Source"
          value={source}
          onChange={(e) => setSource(e.target.value)}
          disabled={running}
          className={field}
        >
          <option value="">Ellaa memories</option>
          {documents.map((d) => (
            <option key={d.id} value={d.id}>
              Document: {d.filename}
            </option>
          ))}
        </select>
        <button
          className={button}
          disabled={running || starting}
          onClick={() => void start(source ? "document" : "memory", source || null, 0)}
        >
          {running ? "Odudhu..." : "Extract"}
        </button>
        {job && job.status === "finished" && job.next_offset !== null && job.source_type && (
          <button
            className={button}
            disabled={starting}
            onClick={() =>
              void start(job.source_type!, job.source_id, job.next_offset!)
            }
          >
            Continue (from {job.next_offset})
          </button>
        )}
      </div>

      {job && job.status !== "idle" && (
        <p aria-live="polite" className="mt-2 text-xs text-slate-400">
          {job.status}: {job.done}/{job.total} passages, {job.added} pudhu facts,{" "}
          {job.skipped} skipped, {job.failed} failed
          {job.message ? `. ${job.message}` : ""}
        </p>
      )}
    </Section>
  );
}