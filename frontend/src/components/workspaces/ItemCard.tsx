"use client";

import { useState } from "react";
import { button, field } from "@/components/knowledge/ui";
import type { Item } from "@/lib/workspaceApi";

interface Props {
  item: Item;
  canEdit: boolean;
  canDelete: boolean;
  onSave: (title: string, text: string, version: number) => Promise<boolean>;
  onDelete: () => void;
  onCopyWorkflow: () => void;
}

export default function ItemCard({
  item,
  canEdit,
  canDelete,
  onSave,
  onDelete,
  onCopyWorkflow,
}: Props) {
  // The draft keeps the version it started from: a newer save by someone else
  // arriving through the refresh does not silently get overwritten.
  const [draft, setDraft] = useState<{ title: string; text: string; version: number } | null>(
    null,
  );
  const [confirm, setConfirm] = useState(false);
  const workflow = item.kind === "workflow";

  async function save() {
    if (!draft || !draft.title.trim()) return;
    if (await onSave(draft.title, draft.text, draft.version)) setDraft(null);
  }

  return (
    <li className="rounded-xl border border-slate-800 p-3 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <span className="rounded-full border border-slate-700 px-2 text-xs text-slate-400">
          {item.kind}
        </span>
        <span className="min-w-0 flex-1 break-words font-medium">{item.title}</span>
        <span className="text-xs text-slate-500">
          {item.author} · v{item.version}
        </span>
      </div>

      {draft ? (
        <div className="mt-2 flex flex-col gap-2">
          <input
            value={draft.title}
            onChange={(e) => setDraft({ ...draft, title: e.target.value })}
            maxLength={100}
            aria-label="Item title"
            className={field}
          />
          <textarea
            value={draft.text}
            onChange={(e) => setDraft({ ...draft, text: e.target.value })}
            maxLength={10000}
            rows={8}
            aria-label="Item text"
            className={`${field} font-mono`}
          />
          {item.version !== draft.version && (
            <p className="text-xs text-amber-300">
              Vera oruthar ippo save pannirukkaanga (v{item.version}). Cancel pannitu thirumba
              Edit pannunga.
            </p>
          )}
          <div className="flex gap-2">
            <button className={button} onClick={() => void save()}>
              Save
            </button>
            <button className={button} onClick={() => setDraft(null)}>
              Cancel
            </button>
          </div>
        </div>
      ) : (
        <details className="mt-2">
          <summary className="cursor-pointer text-xs text-slate-400">Show</summary>
          <pre className="mt-1 max-h-64 overflow-auto whitespace-pre-wrap break-words text-xs">
            {item.text}
          </pre>
        </details>
      )}

      {!draft && (
        <div className="mt-2 flex flex-wrap gap-2">
          {canEdit && !workflow && (
            <button
              className={button}
              onClick={() =>
                setDraft({ title: item.title, text: item.text, version: item.version })
              }
            >
              Edit
            </button>
          )}
          {workflow && (
            <button className={button} onClick={onCopyWorkflow}>
              Copy to my workflows
            </button>
          )}
          {canDelete &&
            (confirm ? (
              <>
                <button className={button} onClick={onDelete}>
                  Confirm delete
                </button>
                <button className={button} onClick={() => setConfirm(false)}>
                  Keep
                </button>
              </>
            ) : (
              <button className={button} onClick={() => setConfirm(true)}>
                Delete
              </button>
            ))}
        </div>
      )}
    </li>
  );
}