"use client";

import type { CheckKind, StepKind, TaskCatalog, TaskStep } from "@/lib/taskApi";

// Phase 33D: edit the steps of a plan before it runs

const FIELD = "rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-sm";
const BUTTON = "rounded-lg border border-slate-700 px-3 py-1 text-sm hover:bg-slate-800";

const KINDS: { value: StepKind; label: string }[] = [
  { value: "tool", label: "Tool" },
  { value: "llm", label: "LLM" },
  { value: "agent", label: "Agent (read-only tools)" },
  { value: "workflow", label: "Saved workflow" },
];

const CHECKS: { value: CheckKind; label: string }[] = [
  { value: "none", label: "No check" },
  { value: "contains", label: "Result contains" },
  { value: "not_contains", label: "Result does not contain" },
  { value: "is_number", label: "Result is a number" },
];

function nextId(steps: TaskStep[]): string {
  let n = 1;
  while (steps.some((s) => s.id === `s${n}`)) n += 1;
  return `s${n}`;
}

export default function PlanEditor({
  steps,
  catalog,
  onChange,
}: {
  steps: TaskStep[];
  catalog: TaskCatalog;
  onChange: (steps: TaskStep[]) => void;
}) {
  const update = (id: string, patch: Partial<TaskStep>) =>
    onChange(steps.map((s) => (s.id === id ? { ...s, ...patch } : s)));

  const remove = (id: string) =>
    onChange(
      steps
        .filter((s) => s.id !== id)
        .map((s) => ({ ...s, depends_on: s.depends_on.filter((d) => d !== id) })),
    );

  const add = () =>
    onChange([
      ...steps,
      {
        id: nextId(steps),
        title: "",
        kind: "tool",
        tool: catalog.tools[0]?.name ?? "",
        workflow_id: null,
        input: "",
        depends_on: [],
        check: { kind: "none", value: "" },
      },
    ]);

  return (
    <div className="flex flex-col gap-3">
      {steps.map((step) => {
        const tool = catalog.tools.find((t) => t.name === step.tool);
        return (
          <fieldset key={step.id} className="flex flex-col gap-2 rounded-xl border border-slate-800 p-3">
            <legend className="px-1 text-xs text-slate-400">{step.id}</legend>
            <div className="flex flex-wrap gap-2">
              <input
                aria-label={`Title of ${step.id}`}
                className={`${FIELD} min-w-0 flex-1`}
                placeholder="Step title"
                maxLength={120}
                value={step.title}
                onChange={(e) => update(step.id, { title: e.target.value })}
              />
              <select
                aria-label={`Kind of ${step.id}`}
                className={FIELD}
                value={step.kind}
                onChange={(e) => update(step.id, { kind: e.target.value as StepKind })}
              >
                {KINDS.map((k) => (
                  <option key={k.value} value={k.value}>{k.label}</option>
                ))}
              </select>
              {step.kind === "tool" && (
                <select
                  aria-label={`Tool of ${step.id}`}
                  className={`${FIELD} max-w-full`}
                  value={step.tool}
                  onChange={(e) => update(step.id, { tool: e.target.value })}
                >
                  <option value="">Choose a tool</option>
                  {catalog.tools.map((t) => (
                    <option key={t.name} value={t.name}>
                      {t.name}{t.needs_approval ? " (approval)" : ""}
                    </option>
                  ))}
                </select>
              )}
              {step.kind === "workflow" && (
                <select
                  aria-label={`Workflow of ${step.id}`}
                  className={`${FIELD} max-w-full`}
                  value={step.workflow_id ?? ""}
                  onChange={(e) =>
                    update(step.id, { workflow_id: e.target.value ? Number(e.target.value) : null })
                  }
                >
                  <option value="">Choose a workflow</option>
                  {catalog.workflows.map((w) => (
                    <option key={w.id} value={w.id}>{w.name}</option>
                  ))}
                </select>
              )}
              <button type="button" className={BUTTON} onClick={() => remove(step.id)}>
                Remove
              </button>
            </div>

            {step.kind === "tool" && tool && (
              <p className="text-xs text-slate-500">{tool.description}</p>
            )}

            <textarea
              aria-label={`Input of ${step.id}`}
              className={`${FIELD} min-h-16`}
              placeholder="Input. {{s1}} = the result of step s1"
              maxLength={4000}
              value={step.input}
              onChange={(e) => update(step.id, { input: e.target.value })}
            />

            <div className="flex flex-wrap items-center gap-3 text-xs text-slate-400">
              {steps.length > 1 && <span>Runs after:</span>}
              {steps
                .filter((other) => other.id !== step.id)
                .map((other) => (
                  <label key={other.id} className="flex items-center gap-1">
                    <input
                      type="checkbox"
                      checked={step.depends_on.includes(other.id)}
                      onChange={(e) =>
                        update(step.id, {
                          depends_on: e.target.checked
                            ? [...step.depends_on, other.id]
                            : step.depends_on.filter((d) => d !== other.id),
                        })
                      }
                    />
                    {other.id}
                  </label>
                ))}
              <select
                aria-label={`Check of ${step.id}`}
                className={FIELD}
                value={step.check.kind}
                onChange={(e) =>
                  update(step.id, { check: { ...step.check, kind: e.target.value as CheckKind } })
                }
              >
                {CHECKS.map((c) => (
                  <option key={c.value} value={c.value}>{c.label}</option>
                ))}
              </select>
              {(step.check.kind === "contains" || step.check.kind === "not_contains") && (
                <input
                  aria-label={`Check text of ${step.id}`}
                  className={FIELD}
                  maxLength={200}
                  value={step.check.value}
                  onChange={(e) =>
                    update(step.id, { check: { ...step.check, value: e.target.value } })
                  }
                />
              )}
            </div>
          </fieldset>
        );
      })}
      {steps.length < catalog.max_steps && (
        <button type="button" className={`${BUTTON} self-start`} onClick={add}>
          Add step
        </button>
      )}
    </div>
  );
}