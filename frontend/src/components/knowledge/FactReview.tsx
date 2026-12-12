"use client";

import { useEffect, useState, type FormEvent } from "react";
import {
  PREDICATES,
  correctFact,
  decideFact,
  deleteFact,
  displayName,
  fetchConflicts,
  fetchFacts,
  keepFact,
  type Conflict,
  type Fact,
  type FactChanges,
  type FactList,
  type FactStatus,
} from "@/lib/knowledgeApi";
import { Section, button, field } from "./ui";

const PAGE = 20;
const STATUSES: FactStatus[] = ["pending", "approved", "rejected", "superseded"];

interface Props {
  token: string;
  version: number;
  onChanged: () => void;
  onShow: (name: string) => void;
  onError: (err: unknown) => void;
}

function sentence(fact: Fact) {
  return (
    <>
      {displayName(fact.subject)} <span className="text-slate-500">{fact.predicate}</span>{" "}
      {displayName(fact.object)}
    </>
  );
}

export default function FactReview({ token, version, onChanged, onShow, onError }: Props) {
  const [status, setStatus] = useState<FactStatus>("pending");
  const [offset, setOffset] = useState(0);
  const [data, setData] = useState<(FactList & { status: FactStatus }) | null>(null);
  const [conflicts, setConflicts] = useState<Conflict[]>([]);
  const [busy, setBusy] = useState(false);
  const [editing, setEditing] = useState<number | null>(null);
  const [deleting, setDeleting] = useState<number | null>(null);

  useEffect(() => {
    let cancelled = false;
    Promise.all([fetchFacts(token, status, PAGE, offset), fetchConflicts(token)])
      .then(([list, found]) => {
        if (cancelled) return;
        // The last fact of a page was moved away: go one page back
        if (list.items.length === 0 && offset > 0) {
          setOffset(Math.max(0, offset - PAGE));
          return;
        }
        setData({ ...list, status });
        setConflicts(found.items);
      })
      .catch((err: unknown) => {
        if (!cancelled) onError(err);
      });
    return () => {
      cancelled = true;
    };
  }, [token, status, offset, version, onError]);

  async function act(action: () => Promise<unknown>) {
    setBusy(true);
    try {
      await action();
      setEditing(null);
      setDeleting(null);
      onChanged();
    } catch (err) {
      onError(err);
    } finally {
      setBusy(false);
    }
  }

  function save(e: FormEvent<HTMLFormElement>, fact: Fact) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    const changes: FactChanges = {};
    for (const key of ["subject", "predicate", "object"] as const) {
      const value = String(form.get(key) ?? "").trim();
      if (value && value !== fact[key]) changes[key] = value;
    }
    if (Object.keys(changes).length === 0) {
      setEditing(null);
      return;
    }
    void act(() => correctFact(token, fact.id, changes));
  }

  const list = data && data.status === status ? data : null;

  return (
    <>
      {conflicts.length > 0 && (
        <Section title={`Conflicts (${conflicts.length})`}>
          <p className="mb-2 text-xs text-slate-400">
            Ondru mattum correct aaga mudiyum. Correct-aanadhula &quot;Keep this&quot; pannunga.
          </p>
          <ul className="flex flex-col gap-2">
            {conflicts.map((c) => (
              <li
                key={`${c.subject}-${c.predicate}`}
                className="rounded-xl border border-amber-900 p-3 text-sm"
              >
                <p className="mb-2 font-medium">
                  {displayName(c.subject)} {c.predicate}
                </p>
                <div className="flex flex-wrap gap-3">
                  {c.facts.map((fact) => (
                    <span key={fact.id} className="flex items-center gap-2">
                      {displayName(fact.object)}
                      <span className="text-xs text-slate-500">({fact.status})</span>
                      <button
                        className={button}
                        disabled={busy}
                        onClick={() => void act(() => keepFact(token, fact.id))}
                      >
                        Keep this
                      </button>
                    </span>
                  ))}
                </div>
              </li>
            ))}
          </ul>
        </Section>
      )}

      <Section title={list ? `Facts (${list.total})` : "Facts"}>
        <div className="mb-3 flex flex-wrap gap-2">
          {STATUSES.map((s) => (
            <button
              key={s}
              aria-pressed={s === status}
              onClick={() => {
                setStatus(s);
                setOffset(0);
                setEditing(null);
                setDeleting(null);
              }}
              className={`${button} ${s === status ? "border-indigo-500 bg-indigo-950" : ""}`}
            >
              {s}
            </button>
          ))}
        </div>

        {!list ? (
          <p className="text-sm text-slate-400">Load aagudhu...</p>
        ) : list.items.length === 0 ? (
          <p className="text-sm text-slate-400">Facts illa.</p>
        ) : (
          <ul className="flex flex-col gap-2">
            {list.items.map((fact) => (
              <li key={fact.id} className="rounded-xl border border-slate-800 p-3 text-sm">
                {editing === fact.id ? (
                  <form onSubmit={(e) => save(e, fact)} className="flex flex-wrap gap-2">
                    <input
                      name="subject"
                      defaultValue={fact.subject}
                      maxLength={100}
                      aria-label="Subject"
                      className={field}
                    />
                    <select
                      name="predicate"
                      defaultValue={fact.predicate}
                      aria-label="Predicate"
                      className={field}
                    >
                      {PREDICATES.map((p) => (
                        <option key={p} value={p}>
                          {p}
                        </option>
                      ))}
                    </select>
                    <input
                      name="object"
                      defaultValue={fact.object}
                      maxLength={100}
                      aria-label="Object"
                      className={field}
                    />
                    <button type="submit" className={button} disabled={busy}>
                      Save (approve aagum)
                    </button>
                    <button type="button" className={button} onClick={() => setEditing(null)}>
                      Cancel
                    </button>
                  </form>
                ) : (
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p>{sentence(fact)}</p>
                    <div className="flex flex-wrap gap-2">
                      {fact.status !== "approved" && (
                        <button
                          className={button}
                          disabled={busy}
                          onClick={() => void act(() => decideFact(token, fact.id, "approve"))}
                        >
                          Approve
                        </button>
                      )}
                      {fact.status !== "rejected" && (
                        <button
                          className={button}
                          disabled={busy}
                          onClick={() => void act(() => decideFact(token, fact.id, "reject"))}
                        >
                          Reject
                        </button>
                      )}
                      {fact.status === "approved" && (
                        <button className={button} onClick={() => onShow(fact.subject)}>
                          Graph
                        </button>
                      )}
                      <button
                        className={button}
                        onClick={() => {
                          setEditing(fact.id);
                          setDeleting(null);
                        }}
                      >
                        Edit
                      </button>
                      {deleting === fact.id ? (
                        <button
                          className="rounded-lg border border-red-800 bg-red-950 px-3 py-1 text-sm text-red-300"
                          disabled={busy}
                          onClick={() => void act(() => deleteFact(token, fact.id))}
                        >
                          Confirm delete
                        </button>
                      ) : (
                        <button className={button} onClick={() => setDeleting(fact.id)}>
                          Delete
                        </button>
                      )}
                    </div>
                  </div>
                )}
                {fact.sources.length > 0 && (
                  <details className="mt-2 text-xs text-slate-400">
                    <summary className="cursor-pointer">
                      Sources ({fact.sources.length})
                    </summary>
                    <ul className="mt-1 space-y-1">
                      {fact.sources.map((s) => (
                        <li key={`${s.source_type}-${s.source_id}`} className="break-words">
                          [{s.source_type}] {s.snippet}
                        </li>
                      ))}
                    </ul>
                  </details>
                )}
              </li>
            ))}
          </ul>
        )}

        {list && list.total > PAGE && (
          <div className="mt-3 flex gap-2">
            <button
              className={button}
              disabled={offset === 0}
              onClick={() => setOffset(Math.max(0, offset - PAGE))}
            >
              Newer
            </button>
            <button
              className={button}
              disabled={offset + PAGE >= list.total}
              onClick={() => setOffset(offset + PAGE)}
            >
              Older
            </button>
          </div>
        )}
      </Section>
    </>
  );
}