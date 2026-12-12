"use client";

import { useEffect, useRef, useState, type ChangeEvent } from "react";
import { deleteDocument, fetchDocuments, uploadDocument } from "@/lib/api";
import type { DocStatus, DocStatusFrame, DocumentInfo } from "@/lib/types";

// Same limit as the backend default (RAG_MAX_UPLOAD_BYTES = 10 MB).
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

interface Props {
  token: string;
  // Live progress frames from the WebSocket, keyed by document id.
  progress: Record<string, DocStatusFrame>;
  // Changes whenever the parent wants the list reloaded (for example "ready" frame).
  refreshKey: number;
  // Lets the parent know the list (used for the RAG toggle).
  onLoaded: (docs: DocumentInfo[]) => void;
}

const BADGE: Record<DocStatus, string> = {
  processing: "bg-amber-950 text-amber-300",
  ready: "bg-emerald-950 text-emerald-300",
  failed: "bg-red-950 text-red-300",
};

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function errorText(err: unknown, fallback: string): string {
  return err instanceof Error ? err.message : fallback;
}

export default function DocumentsPanel({
  token,
  progress,
  refreshKey,
  onLoaded,
}: Props) {
  const [docs, setDocs] = useState<DocumentInfo[]>([]);
  const [localKey, setLocalKey] = useState(0);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);

  // setState happens only inside promise callbacks (lint rule from Phase 5).
  useEffect(() => {
    let cancelled = false;

    fetchDocuments(token)
      .then((list) => {
        if (cancelled) return;
        setDocs(list);
        setLoadError(null);
        onLoaded(list);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setLoadError(errorText(err, "Documents load aagala"));
      });

    return () => {
      cancelled = true;
    };
  }, [token, refreshKey, localKey, onLoaded]);

  async function onFileChosen(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    // Reset so choosing the same file again still fires onChange.
    e.target.value = "";
    if (!file) return;

    setActionError(null);
    if (file.size > MAX_UPLOAD_BYTES) {
      setActionError("File romba periya (max 10 MB).");
      return;
    }
    setUploading(true);
    try {
      await uploadDocument(token, file);
      setLocalKey((k) => k + 1);
    } catch (err) {
      setActionError(errorText(err, "Upload aagala"));
    } finally {
      setUploading(false);
    }
  }

  async function onDelete(doc: DocumentInfo) {
    if (!window.confirm(`"${doc.filename}" delete pannalaama?`)) return;
    setActionError(null);
    try {
      await deleteDocument(token, doc.id);
      setLocalKey((k) => k + 1);
    } catch (err) {
      setActionError(errorText(err, "Delete aagala"));
    }
  }

  return (
    <section className="flex flex-col gap-3 rounded-2xl border border-slate-800 bg-slate-900/40 p-3">
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-semibold">Documents</h2>
        <div className="flex gap-2">
          <button
            onClick={() => setLocalKey((k) => k + 1)}
            className="rounded-lg border border-slate-700 px-2 py-1 text-xs hover:bg-slate-800"
          >
            Refresh
          </button>
          <button
            onClick={() => fileInput.current?.click()}
            disabled={uploading}
            className="rounded-lg bg-indigo-600 px-2 py-1 text-xs font-medium hover:bg-indigo-500 disabled:opacity-50"
          >
            {uploading ? "Uploading..." : "Upload"}
          </button>
        </div>
      </div>

      <input
        ref={fileInput}
        type="file"
        accept=".pdf,.txt,.docx"
        onChange={onFileChosen}
        className="hidden"
      />

      <p className="text-xs text-slate-500">PDF, TXT, DOCX (max 10 MB)</p>

      {loadError && (
        <p className="rounded-lg bg-red-950 px-2 py-1 text-xs text-red-300">
          {loadError}
        </p>
      )}
      {actionError && (
        <p role="alert" className="rounded-lg bg-red-950 px-2 py-1 text-xs text-red-300">
          {actionError}
        </p>
      )}

      {docs.length === 0 && !loadError && (
        <p className="text-xs text-slate-500">Innum document illa.</p>
      )}

      <ul className="space-y-2">
        {docs.map((doc) => {
          const live = progress[doc.id];
          const showBar = doc.status === "processing";
          const pct = live ? Math.max(0, Math.min(100, live.progress)) : 0;
          return (
            <li
              key={doc.id}
              className="space-y-1 rounded-lg border border-slate-800 bg-slate-900 p-2"
            >
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <p className="truncate text-sm" title={doc.filename}>
                    {doc.filename}
                  </p>
                  <p className="text-xs text-slate-500">
                    {formatSize(doc.size_bytes)}
                    {doc.status === "ready" ? ` · ${doc.chunks} chunks` : ""}
                  </p>
                </div>
                <span
                  className={`shrink-0 rounded-full px-2 py-0.5 text-xs ${BADGE[doc.status]}`}
                >
                  {doc.status}
                </span>
              </div>

              {showBar && (
                <div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full bg-indigo-500 transition-all"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <p className="mt-1 text-xs text-slate-400">
                    {live ? `${pct}% · ${live.message}` : "Processing..."}
                  </p>
                </div>
              )}

              {doc.status === "failed" && doc.error && (
                <p className="text-xs text-red-300">{doc.error}</p>
              )}

              <button
                onClick={() => void onDelete(doc)}
                disabled={doc.status === "processing"}
                className="text-xs text-slate-400 hover:text-red-300 disabled:opacity-40"
              >
                Delete
              </button>
            </li>
          );
        })}
      </ul>
    </section>
  );
}