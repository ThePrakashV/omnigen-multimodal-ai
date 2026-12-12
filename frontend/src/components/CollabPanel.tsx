"use client";

import { useCallback, useEffect, useState, type FormEvent } from "react";
import { Section, button, field } from "@/components/knowledge/ui";
import { ApiError } from "@/lib/api";
import {
  fetchCollabStatus,
  runCollab,
  type AvailableModel,
  type CollabMode,
  type CollabResult,
  type CollabStatus,
  type CollabStep,
} from "@/lib/collabApi";

interface Props {
  token: string;
  onAuthExpired: () => void;
}

const ROLE_LABEL: Record<CollabStep["role"], string> = {
  draft: "1. Draft",
  critique: "2. Review",
  final: "3. Final",
  answer: "Answer",
};

const keyOf = (m: AvailableModel) => `${m.provider}|${m.model}`;
const seconds = (ms: number) => `${(ms / 1000).toFixed(1)} s`;

function StepCard({ step }: { step: CollabStep }) {
  return (
    <article className="rounded-xl border border-slate-800 p-3">
      <p className="mb-2 text-xs text-slate-400">
        {ROLE_LABEL[step.role]} · {step.model} ({step.provider}) · {seconds(step.elapsed_ms)}
      </p>
      {step.error ? (
        <p className="text-sm text-red-300">{step.error}</p>
      ) : (
        <p className="whitespace-pre-wrap break-words text-sm">{step.text}</p>
      )}
    </article>
  );
}

export default function CollabPanel({ token, onAuthExpired }: Props) {
  const [info, setInfo] = useState<CollabStatus | null>(null);
  const [mode, setMode] = useState<CollabMode>("review");
  const [question, setQuestion] = useState("");
  // Model keys chosen by the user; "" = use the default for that position
  const [chosen, setChosen] = useState<string[]>(["", "", ""]);
  const [running, setRunning] = useState(false);
  const [waited, setWaited] = useState(0);
  const [result, setResult] = useState<CollabResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const fail = useCallback(
    (err: unknown) => {
      if (err instanceof ApiError && err.status === 401) {
        onAuthExpired();
        return;
      }
      setError(err instanceof Error ? err.message : "Model run aagala");
    },
    [onAuthExpired],
  );

  useEffect(() => {
    let cancelled = false;
    fetchCollabStatus(token)
      .then((status) => {
        if (!cancelled) setInfo(status);
      })
      .catch((err: unknown) => {
        if (!cancelled) fail(err);
      });
    return () => {
      cancelled = true;
    };
  }, [token, fail]);

  // The request answers only at the end, so show how long we have been waiting
  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(() => setWaited((s) => s + 1), 1000);
    return () => window.clearInterval(id);
  }, [running]);

  const models = info?.models ?? [];
  const keys = models.map(keyOf);
  // Defaults: first and second model; the third one is optional in compare
  const picked = [
    chosen[0] || keys[0] || "",
    chosen[1] || keys[1] || "",
    mode === "compare" ? chosen[2] : "",
  ];
  const selected = picked
    .map((key) => models.find((m) => keyOf(m) === key))
    .filter((m): m is AvailableModel => m !== undefined);
  const different = new Set(selected.map(keyOf)).size === selected.length;
  const ready = selected.length >= 2 && different && question.trim() !== "";
  const labels =
    mode === "review" ? ["Writer", "Reviewer"] : ["Model 1", "Model 2", "Model 3 (optional)"];

  async function onSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!ready || running) return;
    setRunning(true);
    setWaited(0);
    setError(null);
    setResult(null);
    try {
      setResult(
        await runCollab(token, {
          question: question.trim(),
          mode,
          participants: selected.map(({ provider, model }) => ({ provider, model })),
        }),
      );
    } catch (err) {
      fail(err);
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="flex flex-col gap-4">
      {error && (
        <div
          role="alert"
          className="flex items-center justify-between gap-2 rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300"
        >
          <span>{error}</span>
          <button className="underline" onClick={() => setError(null)}>
            Close
          </button>
        </div>
      )}

      <Section title="Kelvi kelunga">
        <form onSubmit={onSubmit} className="flex flex-col gap-3">
          <div className="flex flex-wrap gap-2">
            {(["review", "compare"] as const).map((m) => (
              <button
                key={m}
                type="button"
                aria-pressed={mode === m}
                disabled={running}
                onClick={() => {
                  setMode(m);
                  setResult(null);
                }}
                className={`${button} ${mode === m ? "border-indigo-500 bg-indigo-950" : ""}`}
              >
                {m === "review" ? "Review" : "Compare"}
              </button>
            ))}
          </div>
          <p className="text-xs text-slate-400">
            {mode === "review"
              ? "Writer draft ezhudhum, Reviewer thappu sollum, Writer final answer tharum."
              : "Ore kelvi, 2-3 models. Answers pakkathula pakkam, neenga compare pannunga."}
          </p>

          <div className="flex flex-wrap gap-3">
            {labels.map((label, i) => (
              <label key={label} className="flex flex-col gap-1 text-xs text-slate-400">
                {label}
                <select
                  value={picked[i]}
                  disabled={running}
                  onChange={(e) =>
                    setChosen((prev) => prev.map((v, j) => (j === i ? e.target.value : v)))
                  }
                  className={field}
                >
                  {i === 2 && <option value="">None</option>}
                  {models.map((m) => (
                    <option key={keyOf(m)} value={keyOf(m)}>
                      {m.model} ({m.local ? "local" : m.provider})
                    </option>
                  ))}
                </select>
              </label>
            ))}
          </div>

          {info && !info.ollama_reachable && (
            <p className="text-xs text-amber-300">
              Ollama connect aagala. Ollama start panni page-a reload pannunga.
            </p>
          )}
          {info && models.length < 2 && (
            <p className="text-xs text-amber-300">
              Rendu models venum. Example: ollama pull qwen2.5:1.5b
            </p>
          )}
          {!different && <p className="text-xs text-amber-300">Vera vera models select pannunga.</p>}
          {selected.some((m) => !m.local) && (
            <p className="text-xs text-amber-300">
              Cloud model select pannirukkeenga: kelvi (review-la draft-um) andha provider-ku pogum.
            </p>
          )}

          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            maxLength={2000}
            rows={3}
            disabled={running}
            aria-label="Question"
            placeholder="Example: Explain the difference between a list and a tuple in Python."
            className={`${field} w-full resize-y p-3`}
          />

          <div className="flex items-center justify-end gap-3">
            {running && (
              <p aria-live="polite" className="text-xs text-slate-400">
                Models onnu onnaa odudhu... {waited} s (limit {info?.timeout_seconds} s)
              </p>
            )}
            <button type="submit" className={button} disabled={!ready || running}>
              {running ? "Working..." : "Run"}
            </button>
          </div>
        </form>
      </Section>

      {result && result.mode === "review" && (
        <Section title={`Final answer (${seconds(result.elapsed_ms)})`}>
          {result.status === "partial" && (
            <p className="mb-2 text-xs text-amber-300">
              Review mudiyala: idhu review pannaadha draft.
            </p>
          )}
          <p className="whitespace-pre-wrap break-words text-sm">{result.answer}</p>
          <details className="mt-3">
            <summary className="cursor-pointer text-xs text-slate-400">
              Models enna sonnaanga ({result.steps.length} steps)
            </summary>
            <div className="mt-2 flex flex-col gap-2">
              {result.steps.map((step) => (
                <StepCard key={step.role} step={step} />
              ))}
            </div>
          </details>
        </Section>
      )}

      {result && result.mode === "compare" && (
        <Section title={`Answers (${seconds(result.elapsed_ms)})`}>
          <div className="grid gap-2 md:grid-cols-2">
            {result.steps.map((step) => (
              <StepCard key={`${step.provider}|${step.model}`} step={step} />
            ))}
          </div>
        </Section>
      )}
    </div>
  );
}