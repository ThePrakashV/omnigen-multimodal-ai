"use client";

import { useEffect, useState, type FormEvent } from "react";
import { createMemory, deleteMemory, fetchMemories } from "@/lib/api";
import type { MemoryInfo, MemoryKind } from "@/lib/types";

interface Props {
  token: string;
  // Tells the parent how many memories exist (used for the "use memory" checkbox).
  onLoaded: (count: number) => void;
}

function errorText(err: unknown, fallback: string): string {
  return err instanceof Error ? err.message : fallback;
}

export default function MemoryPanel({ token, onLoaded }: Props) {
  const [items, setItems] = useState<MemoryInfo[]>([]);
  const [localKey, setLocalKey] = useState(0);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [kind, setKind] = useState<MemoryKind>("fact");
  const [busy, setBusy] = useState(false);

  // setState happens only inside promise callbacks (lint rule from Phase 5).
  useEffect(() => {
    let cancelled = false;

    fetchMemories(token)
      .then((list) => {
        if (cancelled) return;
        setItems(list);
        setLoadError(null);
        onLoaded(list.length);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setLoadError(errorText(err, "Memories load aagala"));
      });

    return () => {
      cancelled = true;
    };
  }, [token, localKey, onLoaded]);

  async function onAdd(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const content = text.trim();
    if (!content) return;
    setActionError(null);
    setBusy(true);
    try {
      await createMemory(token, content, kind);
      setText("");
      setLocalKey((k) => k + 1);
    } catch (err) {
      setActionError(errorText(err, "Memory save aagala"));
    } finally {
      setBusy(false);
    }
  }

  async function onDelete(item: MemoryInfo) {
    setActionError(null);
    try {
      await deleteMemory(token, item.id);
      setLocalKey((k) => k + 1);
    } catch (err) {
      setActionError(errorText(err, "Delete aagala"));
    }
  }

  return (
    <section className="flex flex-col gap-3 rounded-2xl border border-slate-800 bg-slate-900/40 p-3">
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-semibold">Memories</h2>
        <button
          onClick={() => setLocalKey((k) => k + 1)}
          className="rounded-lg border border-slate-700 px-2 py-1 text-xs hover:bg-slate-800"
        >
          Refresh
        </button>
      </div>

      <form onSubmit={onAdd} className="space-y-2">
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          rows={2}
          maxLength={1000}
          placeholder="Ex: My favourite drink is filter coffee"
          className="w-full resize-none rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-xs outline-none focus:border-indigo-500"
        />
        <div className="flex items-center gap-2">
          <select
            aria-label="Memory kind"
            value={kind}
            onChange={(e) => setKind(e.target.value as MemoryKind)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-xs"
          >
            <option value="fact">fact</option>
            <option value="episode">episode</option>
          </select>
          <button
            type="submit"
            disabled={busy || !text.trim()}
            className="rounded-lg bg-indigo-600 px-2 py-1 text-xs font-medium hover:bg-indigo-500 disabled:opacity-50"
          >
            {busy ? "Saving..." : "Add"}
          </button>
        </div>
      </form>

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

      {items.length === 0 && !loadError && (
        <p className="text-xs text-slate-500">Innum memory illa.</p>
      )}

      <ul className="space-y-2">
        {items.map((item) => (
          <li
            key={item.id}
            className="space-y-1 rounded-lg border border-slate-800 bg-slate-900 p-2"
          >
            <p className="break-words text-xs">{item.content}</p>
            <div className="flex items-center justify-between">
              <span className="rounded-full bg-slate-800 px-2 py-0.5 text-xs text-slate-400">
                {item.kind}
              </span>
              <button
                onClick={() => void onDelete(item)}
                className="text-xs text-slate-400 hover:text-red-300"
              >
                Delete
              </button>
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}