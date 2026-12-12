"use client";

import { button, field, Section } from "@/components/knowledge/ui";
import type { Run, SpecNode } from "@/lib/workflowApi";

interface Props {
  inputNodes: SpecNode[];
  values: Record<string, string>;
  onValue: (name: string, value: string) => void;
  run: Run | null;
  history: Run[];
  busy: boolean;
  onRun: () => void;
  onCancel: () => void;
  onShow: (run: Run) => void;
}

export default function RunPanel(props: Props) {
  const { inputNodes, values, run, history, busy } = props;
  const running = run?.status === "running";

  return (
    <Section title="Run">
      <div className="flex flex-col gap-2">
        {inputNodes.map((node) => {
          const name = String(node.config.name ?? "").trim();
          return (
            <label key={node.id} className="flex flex-col gap-1 text-xs text-slate-300">
              Input: {name || node.id}
              <textarea
                rows={2}
                maxLength={4000}
                value={values[name] ?? ""}
                placeholder={String(node.config.default ?? "")}
                onChange={(e) => props.onValue(name, e.target.value)}
                className={field}
              />
            </label>
          );
        })}
        <div className="flex gap-2">
          <button type="button" className={button} disabled={busy || running} onClick={props.onRun}>
            Run
          </button>
          {running && (
            <button type="button" className={button} onClick={props.onCancel}>
              Cancel
            </button>
          )}
        </div>

        {run && (
          <div className="rounded-lg border border-slate-800 p-2 text-sm" aria-live="polite">
            <p>
              Status: <b>{run.status}</b>
            </p>
            {running && (
              <p className="text-xs text-slate-400">
                Tool approval kettaa Security page-la approve pannunga.
              </p>
            )}
            {run.error && <p className="break-words text-red-400">{run.error}</p>}
            {Object.entries(run.outputs).map(([name, text]) => (
              <div key={name} className="mt-2">
                <p className="text-xs text-slate-400">Output: {name}</p>
                <pre className="max-h-64 overflow-auto whitespace-pre-wrap break-words">{text}</pre>
              </div>
            ))}
            <details className="mt-2">
              <summary className="cursor-pointer text-xs text-slate-400">Node outputs</summary>
              {Object.entries(run.nodes).map(([id, node]) => (
                <div key={id} className="mt-1 text-xs">
                  <b>{id}</b>: {node.state}
                  {node.output && (
                    <pre className="max-h-32 overflow-auto whitespace-pre-wrap break-words text-slate-400">
                      {node.output}
                    </pre>
                  )}
                </div>
              ))}
            </details>
          </div>
        )}

        {history.length > 0 && (
          <details>
            <summary className="cursor-pointer text-xs text-slate-400">
              History ({history.length})
            </summary>
            <ul className="mt-1 flex flex-col gap-1">
              {history.map((item) => (
                <li key={item.id}>
                  <button type="button" className={button} onClick={() => props.onShow(item)}>
                    {new Date(item.started_at).toLocaleString()} · {item.status}
                  </button>
                </li>
              ))}
            </ul>
          </details>
        )}
      </div>
    </Section>
  );
}