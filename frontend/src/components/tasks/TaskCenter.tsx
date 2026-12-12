"use client";

import { useCallback, useEffect, useState } from "react";
import PlanEditor from "@/components/tasks/PlanEditor";
import { ApiError } from "@/lib/api";
import {
  cancelTask,
  createTask,
  decideApproval,
  deleteTask,
  fetchTaskCatalog,
  fetchTasks,
  generatePlan,
  runTask,
  savePlan,
  type Task,
  type TaskCatalog,
  type TaskStep,
} from "@/lib/taskApi";

// Phase 33D: goal -> plan -> you press Run -> watch, approve, cancel -> history

const BUTTON =
  "rounded-lg border border-slate-700 px-3 py-1 text-sm hover:bg-slate-800 disabled:opacity-50";
const PRIMARY =
  "rounded-lg border border-indigo-500 bg-indigo-950 px-3 py-1 text-sm text-indigo-200 hover:bg-indigo-900 disabled:opacity-50";

const POLL_MS = 1500;

export default function TaskCenter({
  token,
  onAuthExpired,
}: {
  token: string;
  onAuthExpired: () => void;
}) {
  const [catalog, setCatalog] = useState<TaskCatalog | null>(null);
  const [tasks, setTasks] = useState<Task[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [goal, setGoal] = useState("");
  // Unsaved edits of the selected plan; null = show what the server has
  const [draft, setDraft] = useState<TaskStep[] | null>(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");

  const report = useCallback(
    (err: unknown) => {
      if (err instanceof ApiError && err.status === 401) {
        onAuthExpired();
        return;
      }
      if (err instanceof ApiError) {
        const list = Array.isArray(err.details) ? `: ${err.details.join(" | ")}` : "";
        setError(err.message + list);
      } else {
        setError("Something went wrong");
      }
    },
    [onAuthExpired],
  );

  const refresh = useCallback(async () => {
    try {
      setTasks(await fetchTasks(token));
    } catch (err) {
      report(err);
    }
  }, [token, report]);

  useEffect(() => {
    let cancelled = false;
    Promise.all([fetchTaskCatalog(token), fetchTasks(token)])
      .then(([newCatalog, newTasks]) => {
        if (cancelled) return;
        setCatalog(newCatalog);
        setTasks(newTasks);
      })
      .catch((err) => {
        if (!cancelled) report(err);
      });
    return () => {
      cancelled = true;
    };
  }, [token, report]);

  const running = tasks.some((t) => t.status === "running");
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => void refresh(), POLL_MS);
    return () => window.clearInterval(timer);
  }, [running, refresh]);

  const task = tasks.find((t) => t.id === selectedId) ?? null;
  const steps = draft ?? task?.plan.steps ?? [];

  function select(id: string) {
    setSelectedId(id);
    setDraft(null);
    setError("");
  }

  // Runs one button action, shows its error, and reloads the list
  async function act(name: string, work: () => Promise<unknown>) {
    setBusy(name);
    setError("");
    try {
      await work();
    } catch (err) {
      report(err);
    }
    await refresh();
    setBusy("");
  }

  const create = () =>
    act("create", async () => {
      const made = await createTask(token, goal.trim());
      setGoal("");
      setDraft(null);
      setSelectedId(made.id);
    });

  const save = (id: string) =>
    act("save", async () => {
      await savePlan(token, id, steps);
      setDraft(null);
    });

  const plan = (id: string) =>
    act("plan", async () => {
      await generatePlan(token, id);
      setDraft(null);
    });

  const run = (id: string) =>
    act("run", async () => {
      if (draft) await savePlan(token, id, draft);
      setDraft(null);
      await runTask(token, id);
    });

  if (!catalog) {
    return <p className="text-sm text-slate-400">{error || "Loading..."}</p>;
  }

  const editable = task !== null && task.status !== "running";

  return (
    <div className="grid gap-4 md:grid-cols-[18rem_1fr]">
      <aside className="flex flex-col gap-2">
        <textarea
          aria-label="Goal"
          className="min-h-20 rounded-lg border border-slate-700 bg-slate-900 p-2 text-sm"
          placeholder="Goal, for example: add 25 and 17, then explain the result"
          maxLength={1000}
          value={goal}
          onChange={(e) => setGoal(e.target.value)}
        />
        <button type="button" className={PRIMARY} disabled={!goal.trim() || !!busy} onClick={create}>
          Create task
        </button>
        <h2 className="mt-2 text-sm font-semibold">History</h2>
        {tasks.length === 0 && <p className="text-xs text-slate-500">No tasks yet.</p>}
        <ul className="flex flex-col gap-1">
          {tasks.map((t) => (
            <li key={t.id}>
              <button
                type="button"
                onClick={() => select(t.id)}
                aria-current={t.id === selectedId ? "true" : undefined}
                className={`w-full rounded-lg border px-2 py-1 text-left text-sm ${
                  t.id === selectedId
                    ? "border-indigo-500 bg-indigo-950"
                    : "border-slate-800 hover:bg-slate-900"
                }`}
              >
                <span className="line-clamp-2">{t.goal}</span>
                <span className="text-xs text-slate-400">
                  {t.status}
                  {t.status === "done" && (t.verified ? ", verified" : ", not fully verified")}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </aside>

      <section className="flex min-w-0 flex-col gap-3">
        {error && (
          <p role="alert" className="rounded-lg border border-red-800 bg-red-950 p-2 text-sm text-red-200">
            {error}
          </p>
        )}
        {!task && <p className="text-sm text-slate-400">Create a task or choose one.</p>}
        {task && (
          <>
            <div className="flex flex-wrap items-center gap-2">
              {editable && (
                <>
                  <button type="button" className={BUTTON} disabled={!!busy} onClick={() => plan(task.id)}>
                    {busy === "plan" ? "Planning..." : "Make plan with LLM"}
                  </button>
                  <button type="button" className={BUTTON} disabled={!!busy || !draft} onClick={() => save(task.id)}>
                    Save plan
                  </button>
                  <button
                    type="button"
                    className={PRIMARY}
                    disabled={!!busy || steps.length === 0 || (task.status === "done" && !draft)}
                    onClick={() => run(task.id)}
                  >
                    {task.status === "draft" || draft ? "Approve plan and run" : "Resume"}
                  </button>
                  <button
                    type="button"
                    className={BUTTON}
                    disabled={!!busy}
                    onClick={() => act("delete", () => deleteTask(token, task.id))}
                  >
                    Delete
                  </button>
                </>
              )}
              {task.status === "running" && (
                <button type="button" className={BUTTON} onClick={() => act("cancel", () => cancelTask(token, task.id))}>
                  Cancel
                </button>
              )}
              <span className="text-sm text-slate-400">Status: {task.status}</span>
            </div>
            {task.error && <p className="text-sm text-amber-300">{task.error}</p>}

            {Object.keys(task.steps).length > 0 && !draft && (
              <ol className="flex flex-col gap-2">
                {task.plan.steps.map((step) => {
                  const state = task.steps[step.id];
                  if (!state) return null;
                  return (
                    <li key={step.id} className="rounded-xl border border-slate-800 p-3 text-sm">
                      <p className="font-medium">
                        {step.id}. {step.title || step.tool || step.kind}
                        <span className="ml-2 text-xs text-slate-400">
                          {state.state}
                          {state.verdict && `, ${state.verdict}`}
                        </span>
                      </p>
                      {state.state === "waiting_approval" && (
                        <div className="mt-2 flex flex-col gap-2 rounded-lg border border-amber-700 bg-amber-950 p-2">
                          <p>
                            <strong>{step.tool}</strong> run panna anumadhi venum. Input:
                          </p>
                          <pre className="max-h-60 overflow-auto whitespace-pre-wrap break-words text-xs">
                            {state.input}
                          </pre>
                          <div className="flex gap-2">
                            <button
                              type="button"
                              className={PRIMARY}
                              onClick={() => act("approve", () => decideApproval(token, state.approval_id, true))}
                            >
                              Approve
                            </button>
                            <button
                              type="button"
                              className={BUTTON}
                              onClick={() => act("deny", () => decideApproval(token, state.approval_id, false))}
                            >
                              Deny
                            </button>
                          </div>
                        </div>
                      )}
                      {state.output && (
                        <pre className="mt-2 max-h-60 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-slate-900 p-2 text-xs">
                          {state.output}
                        </pre>
                      )}
                      {state.reason && <p className="mt-1 text-xs text-slate-400">{state.reason}</p>}
                    </li>
                  );
                })}
              </ol>
            )}

            {editable && <PlanEditor steps={steps} catalog={catalog} onChange={setDraft} />}
          </>
        )}
      </section>
    </div>
  );
}