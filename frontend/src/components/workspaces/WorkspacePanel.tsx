"use client";

import { useCallback, useEffect, useState, type FormEvent } from "react";
import { Section, button, field } from "@/components/knowledge/ui";
import ItemCard from "@/components/workspaces/ItemCard";
import { ApiError } from "@/lib/api";
import { fetchWorkflows, type SavedWorkflow } from "@/lib/workflowApi";
import {
  addItem,
  addMember,
  changeRole,
  copyWorkflow,
  createWorkspace,
  deleteItem,
  deleteWorkspace,
  fetchWorkspace,
  fetchWorkspaces,
  removeMember,
  shareWorkflow,
  updateItem,
  type ItemKind,
  type Role,
  type Workspace,
  type WorkspaceDetail,
} from "@/lib/workspaceApi";

const REFRESH_MS = 5000; // other members' changes show up within this time

const RULES_EXAMPLE = `{
  "rules": [{ "name": "r1", "if_all": ["rain"], "then": "wet road" }],
  "facts": ["rain"]
}`;

interface Props {
  token: string;
  userId: number;
  onAuthExpired: () => void;
}

export default function WorkspacePanel({ token, userId, onAuthExpired }: Props) {
  const [spaces, setSpaces] = useState<Workspace[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [detail, setDetail] = useState<WorkspaceDetail | null>(null);
  const [workflows, setWorkflows] = useState<SavedWorkflow[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);

  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [role, setRole] = useState<Role>("viewer");
  const [kind, setKind] = useState<ItemKind>("note");
  const [title, setTitle] = useState("");
  const [text, setText] = useState("");
  const [workflowId, setWorkflowId] = useState("");
  const [confirmDelete, setConfirmDelete] = useState(false);

  const refresh = useCallback(() => setRefreshKey((k) => k + 1), []);

  const fail = useCallback(
    (err: unknown) => {
      if (err instanceof ApiError && err.status === 401) {
        onAuthExpired();
        return;
      }
      setError(err instanceof Error ? err.message : "Workspace action aagala.");
    },
    [onAuthExpired],
  );

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        const list = await fetchWorkspaces(token);
        if (cancelled) return;
        setSpaces(list);
        const current = list.find((w) => w.id === selected) ?? list[0];
        if (!current) {
          setDetail(null);
          setSelected(null);
          return;
        }
        if (current.id !== selected) {
          setSelected(current.id);
          return;
        }
        const next = await fetchWorkspace(token, current.id);
        if (!cancelled) setDetail(next);
      } catch (err) {
        if (!cancelled) fail(err);
      }
    };
    void load();
    const timer = window.setInterval(() => void load(), REFRESH_MS);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [token, selected, refreshKey, fail]);

  useEffect(() => {
    let cancelled = false;
    fetchWorkflows(token)
      .then((list) => {
        if (!cancelled) setWorkflows(list);
      })
      .catch((err: unknown) => {
        if (!cancelled) fail(err);
      });
    return () => {
      cancelled = true;
    };
  }, [token, refreshKey, fail]);

  async function act(work: () => Promise<unknown>, done?: string): Promise<boolean> {
    setError(null);
    setNotice(null);
    try {
      await work();
      if (done) setNotice(done);
      refresh();
      return true;
    } catch (err) {
      fail(err);
      refresh();
      return false;
    }
  }

  function open(id: number) {
    setSelected(id);
    setDetail(null);
    setError(null);
    setNotice(null);
    setConfirmDelete(false);
  }

  async function create(event: FormEvent) {
    event.preventDefault();
    if (!name.trim()) return;
    await act(async () => {
      const made = await createWorkspace(token, name.trim());
      setName("");
      open(made.id);
    });
  }

  async function invite(event: FormEvent) {
    event.preventDefault();
    if (!detail || !email.trim()) return;
    if (await act(() => addMember(token, detail.id, email.trim(), role), "Member added.")) {
      setEmail("");
    }
  }

  async function createItem(event: FormEvent) {
    event.preventDefault();
    if (!detail || !title.trim()) return;
    if (await act(() => addItem(token, detail.id, kind, title.trim(), text), "Item added.")) {
      setTitle("");
      setText("");
    }
  }

  // Do not show another workspace's data while the newly selected one loads
  const space = detail && detail.id === selected ? detail : null;
  const isOwner = space?.role === "owner";
  const canWrite = space !== null && space.role !== "viewer";

  return (
    <div className="flex flex-col gap-4">
      {error && (
        <p role="alert" className="rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300">
          {error}
        </p>
      )}
      {notice && <p className="text-sm text-emerald-300">{notice}</p>}

      <Section title="My workspaces">
        <div className="mb-3 flex flex-wrap gap-2">
          {spaces.length === 0 && <p className="text-sm text-slate-400">Workspace illa.</p>}
          {spaces.map((w) => (
            <button
              key={w.id}
              onClick={() => open(w.id)}
              aria-pressed={w.id === selected}
              className={`${button} ${w.id === selected ? "border-indigo-500 bg-indigo-950" : ""}`}
            >
              {w.name} <span className="text-xs text-slate-400">({w.role})</span>
            </button>
          ))}
        </div>
        <form onSubmit={(e) => void create(e)} className="flex flex-wrap gap-2">
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            maxLength={100}
            placeholder="Pudhu workspace peru"
            aria-label="Workspace name"
            className={`${field} min-w-0 flex-1`}
          />
          <button type="submit" className={button} disabled={!name.trim()}>
            Create
          </button>
        </form>
      </Section>

      {space && (
        <>
          <Section title={`Members (${space.members.length})`}>
            <ul className="flex flex-col gap-2 text-sm">
              {space.members.map((m) => (
                <li key={m.user_id} className="flex flex-wrap items-center gap-2">
                  <span className="min-w-0 flex-1 break-words">
                    {m.full_name} <span className="text-xs text-slate-400">{m.email}</span>
                  </span>
                  {isOwner && m.role !== "owner" ? (
                    <select
                      value={m.role}
                      aria-label={`Role of ${m.full_name}`}
                      onChange={(e) =>
                        void act(() =>
                          changeRole(token, space.id, m.user_id, e.target.value as Role),
                        )
                      }
                      className={field}
                    >
                      <option value="viewer">viewer</option>
                      <option value="editor">editor</option>
                    </select>
                  ) : (
                    <span className="text-xs text-slate-400">{m.role}</span>
                  )}
                  {m.role !== "owner" && (isOwner || m.user_id === userId) && (
                    <button
                      className={button}
                      onClick={() => void act(() => removeMember(token, space.id, m.user_id))}
                    >
                      {m.user_id === userId ? "Leave" : "Remove"}
                    </button>
                  )}
                </li>
              ))}
            </ul>
            {isOwner && (
              <form onSubmit={(e) => void invite(e)} className="mt-3 flex flex-wrap gap-2">
                <input
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="Register panna user email"
                  aria-label="Member email"
                  className={`${field} min-w-0 flex-1`}
                />
                <select
                  value={role}
                  onChange={(e) => setRole(e.target.value as Role)}
                  aria-label="Member role"
                  className={field}
                >
                  <option value="viewer">viewer</option>
                  <option value="editor">editor</option>
                </select>
                <button type="submit" className={button} disabled={!email.trim()}>
                  Add member
                </button>
              </form>
            )}
          </Section>

          <Section title={`Shared items (${space.items.length})`}>
            {space.items.some((i) => i.kind === "workflow") && (
              <p className="mb-2 text-xs text-amber-300">
                Shared workflow unga account-oda tools use pannum. Copy panna apram Workflows
                page-la check pannitu run pannunga.
              </p>
            )}
            <ul className="flex flex-col gap-2">
              {space.items.map((item) => (
                <ItemCard
                  key={item.id}
                  item={item}
                  canEdit={canWrite}
                  canDelete={isOwner || (canWrite && item.author_id === userId)}
                  onSave={(t, body, version) =>
                    act(() => updateItem(token, space.id, item.id, t, body, version), "Saved.")
                  }
                  onDelete={() => void act(() => deleteItem(token, space.id, item.id))}
                  onCopyWorkflow={() =>
                    void act(
                      () => copyWorkflow(token, space.id, item.id),
                      "Unga Workflows page-la copy aayiduchu.",
                    )
                  }
                />
              ))}
            </ul>

            {canWrite && (
              <>
                <form onSubmit={(e) => void createItem(e)} className="mt-3 flex flex-col gap-2">
                  <div className="flex flex-wrap gap-2">
                    <select
                      value={kind}
                      onChange={(e) => setKind(e.target.value as ItemKind)}
                      aria-label="Item kind"
                      className={field}
                    >
                      <option value="note">note</option>
                      <option value="rules">rule set</option>
                    </select>
                    <input
                      value={title}
                      onChange={(e) => setTitle(e.target.value)}
                      maxLength={100}
                      placeholder="Title"
                      aria-label="New item title"
                      className={`${field} min-w-0 flex-1`}
                    />
                  </div>
                  <textarea
                    value={text}
                    onChange={(e) => setText(e.target.value)}
                    maxLength={10000}
                    rows={4}
                    placeholder={kind === "rules" ? RULES_EXAMPLE : "Note"}
                    aria-label="New item text"
                    className={`${field} font-mono`}
                  />
                  <div>
                    <button type="submit" className={button} disabled={!title.trim()}>
                      Add item
                    </button>
                  </div>
                </form>

                {workflows.length > 0 && (
                  <div className="mt-3 flex flex-wrap gap-2">
                    <select
                      value={workflowId}
                      onChange={(e) => setWorkflowId(e.target.value)}
                      aria-label="My workflow"
                      className={`${field} min-w-0 flex-1`}
                    >
                      <option value="">En saved workflow...</option>
                      {workflows.map((w) => (
                        <option key={w.id} value={w.id}>
                          {w.name}
                        </option>
                      ))}
                    </select>
                    <button
                      className={button}
                      disabled={!workflowId}
                      onClick={() =>
                        void act(
                          () => shareWorkflow(token, space.id, Number(workflowId)),
                          "Workflow copy share aayiduchu.",
                        )
                      }
                    >
                      Share copy
                    </button>
                  </div>
                )}
              </>
            )}
          </Section>

          <Section title="Activity (latest 30)">
            <ul className="flex flex-col gap-1 text-xs text-slate-400">
              {space.activity.map((a) => (
                <li key={a.id} className="break-words">
                  <span className="text-slate-300">{a.user}</span> · {a.action} · {a.detail}
                </li>
              ))}
            </ul>
          </Section>

          {isOwner && (
            <div className="flex flex-wrap gap-2">
              {confirmDelete ? (
                <>
                  <button
                    className="rounded-lg border border-red-800 bg-red-950 px-3 py-1 text-sm text-red-300"
                    onClick={() => {
                      setConfirmDelete(false);
                      void act(() => deleteWorkspace(token, space.id), "Workspace deleted.");
                    }}
                  >
                    Confirm delete for all members
                  </button>
                  <button className={button} onClick={() => setConfirmDelete(false)}>
                    Cancel
                  </button>
                </>
              ) : (
                <button className={button} onClick={() => setConfirmDelete(true)}>
                  Delete workspace
                </button>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}