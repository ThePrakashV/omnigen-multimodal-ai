"use client";

import { useEffect, useRef, useState } from "react";
import { ApiError } from "@/lib/api";
import {
  fetchReasoningStatus,
  runDecide,
  runPlan,
  runRules,
  runSchedule,
  solveQuestion,
} from "@/lib/reasoningApi";
import type {
  DecideResult,
  DirectMode,
  PlanResult,
  ReasoningMode,
  ReasoningOutcome,
  ReasoningStatusInfo,
  RulesResult,
  ScheduleResult,
  SolveResponse,
} from "@/lib/reasoningTypes";

const MAX_QUESTION = 2000;
const SAMPLE_QUESTION =
  "Task A takes 2 days. Task B takes 3 days and starts after A. Deadline is 4 days. Will we meet it?";

const TABS: { mode: ReasoningMode; label: string }[] = [
  { mode: "ask", label: "Ask" },
  { mode: "rules", label: "Rules" },
  { mode: "plan", label: "Plan" },
  { mode: "schedule", label: "Schedule" },
  { mode: "decide", label: "Decide" },
];

const HINTS: Record<ReasoningMode, string> = {
  ask: "Question-ah English-la ezhudhu. Model adhai oru structured problem-ah maathum, appuram engine solve pannum. Small model, adhaanaal 1-2 nimisham aagalam.",
  rules: "IF-THEN rules + facts. Rules fire aagi pudhu facts varum. 'explain' la kudutha fact-ku why-chain kaattum.",
  plan: "Start facts, goal, actions (requires, adds, removes). Shortest step plan varum.",
  schedule: "Tasks, duration (whole number), after (dependencies), optional deadline. Start time, total, critical path varum.",
  decide: "Options x criteria. Weight pottu score pannum. higher_is_better=false na kuraiya irundha nalladhu (price maadhiri).",
};

const EXAMPLES: Record<DirectMode, string> = {
  rules: JSON.stringify(
    {
      rules: [
        { name: "r1", if_all: ["has_fever", "has_cough"], then: "maybe_flu" },
        { name: "r2", if_all: ["maybe_flu"], then: "needs_rest" },
      ],
      facts: ["has_fever", "has_cough"],
      explain: ["needs_rest"],
    },
    null,
    2,
  ),
  plan: JSON.stringify(
    {
      start: ["has_kettle", "has_cup", "has_teabag"],
      goal: ["tea_ready"],
      actions: [
        { name: "boil water", requires: ["has_kettle"], adds: ["hot_water"] },
        { name: "add teabag", requires: ["has_cup", "has_teabag"], adds: ["cup_with_tea"] },
        {
          name: "pour",
          requires: ["hot_water", "cup_with_tea"],
          adds: ["tea_ready"],
          removes: ["hot_water"],
        },
      ],
    },
    null,
    2,
  ),
  schedule: JSON.stringify(
    {
      tasks: [
        { name: "design", duration: 3 },
        { name: "backend", duration: 5, after: ["design"] },
        { name: "frontend", duration: 2, after: ["design"] },
        { name: "test", duration: 2, after: ["backend", "frontend"] },
      ],
      deadline: 12,
    },
    null,
    2,
  ),
  decide: JSON.stringify(
    {
      options: {
        "Laptop A": { price: 500, battery: 10 },
        "Laptop B": { price: 300, battery: 8 },
        "Laptop C": { price: 400, battery: 6 },
      },
      criteria: [
        { name: "price", weight: 2, higher_is_better: false },
        { name: "battery", weight: 1, higher_is_better: true },
      ],
    },
    null,
    2,
  ),
};

// ---------------------------------------------------------------- result views

function RulesView({ result }: { result: RulesResult }) {
  return (
    <div className="space-y-3 text-sm">
      <p className="text-slate-300">
        {result.derived.length === 0
          ? "Pudhu fact ethuvum varala."
          : `${result.derived.length} pudhu fact(s) derive aachu (${result.rounds} round).`}
      </p>
      {result.steps.length > 0 && (
        <ol className="space-y-1">
          {result.steps.map((s, i) => (
            <li key={`${s.rule}-${i}`} className="rounded-lg bg-slate-900 px-3 py-2">
              <span className="text-indigo-300">{s.rule}</span>: {s.because.join(" + ")} {"->"}{" "}
              <span className="font-medium text-emerald-300">{s.derived}</span>
            </li>
          ))}
        </ol>
      )}
      {Object.entries(result.explanations).map(([fact, chain]) => (
        <div key={fact} className="rounded-lg border border-slate-700 px-3 py-2">
          <p className="font-medium">Why: {fact}</p>
          {chain.length === 0 ? (
            <p className="text-slate-400">Idhu nee kudutha fact, proof thevai illa.</p>
          ) : (
            <ul className="list-disc pl-5 text-slate-300">
              {chain.map((s, i) => (
                <li key={`${s.rule}-${i}`}>
                  {s.rule}: {s.because.join(" + ")} {"->"} {s.derived}
                </li>
              ))}
            </ul>
          )}
        </div>
      ))}
      {result.not_found.length > 0 && (
        <p className="text-amber-300">Known fact illa: {result.not_found.join(", ")}</p>
      )}
      <p className="text-xs text-slate-500">All facts: {result.facts.join(", ")}</p>
    </div>
  );
}

function PlanView({ result }: { result: PlanResult }) {
  const message: Record<PlanResult["reason"], string> = {
    found: "Plan kedaichuduchu.",
    goal_already_met: "Goal already meet aagiduchu, steps thevai illa.",
    no_plan: "Kudutha actions-la goal reach panna mudiyadhu.",
    limit_reached: "Search limit-kulla plan kedaikkala.",
  };
  return (
    <div className="space-y-2 text-sm">
      <p className={result.found ? "text-emerald-300" : "text-amber-300"}>
        {message[result.reason]}
      </p>
      {result.steps.length > 0 && (
        <ol className="list-decimal space-y-1 pl-6">
          {result.steps.map((s, i) => (
            <li key={`${s}-${i}`}>{s}</li>
          ))}
        </ol>
      )}
      <p className="text-xs text-slate-500">Nodes explored: {result.nodes_explored}</p>
    </div>
  );
}

function ScheduleView({ result }: { result: ScheduleResult }) {
  const critical = new Set(result.critical_path);
  return (
    <div className="space-y-3 text-sm">
      <p>
        Total time: <span className="font-medium">{result.total}</span>
        {result.meets_deadline === null ? null : result.meets_deadline ? (
          <span className="ml-2 text-emerald-300">Deadline meet aagum</span>
        ) : (
          <span className="ml-2 text-red-300">Deadline miss aagum</span>
        )}
      </p>
      <p className="text-slate-300">Critical path: {result.critical_path.join(" -> ")}</p>
      <div className="space-y-1">
        {result.items.map((item) => (
          <div key={item.name} className="flex items-center gap-2">
            <span className="w-24 shrink-0 truncate text-slate-300" title={item.name}>
              {item.name}
            </span>
            <div className="relative h-5 flex-1 rounded bg-slate-900">
              <div
                className={`absolute h-5 rounded ${
                  critical.has(item.name) ? "bg-indigo-500" : "bg-slate-600"
                }`}
                style={{
                  left: `${(item.start / result.total) * 100}%`,
                  width: `${((item.end - item.start) / result.total) * 100}%`,
                }}
              />
            </div>
            <span className="w-14 shrink-0 text-right text-xs text-slate-400">
              {item.start}-{item.end}
            </span>
          </div>
        ))}
      </div>
      <p className="text-xs text-slate-500">Indigo bar = critical path.</p>
    </div>
  );
}

function DecideView({ result }: { result: DecideResult }) {
  return (
    <div className="space-y-3 text-sm">
      <p>
        Best: <span className="font-medium text-emerald-300">{result.best}</span>
        {result.tie && <span className="ml-2 text-amber-300">(next option-oda tie)</span>}
        {result.margin !== null && !result.tie && (
          <span className="ml-2 text-slate-400">lead {result.margin}</span>
        )}
      </p>
      <ul className="space-y-2">
        {result.ranking.map((o) => (
          <li key={o.name} className="rounded-lg bg-slate-900 px-3 py-2">
            <div className="flex justify-between">
              <span>{o.name}</span>
              <span className="font-medium">{o.score}</span>
            </div>
            <div className="mt-1 h-2 rounded bg-slate-800">
              <div className="h-2 rounded bg-indigo-500" style={{ width: `${Math.min(o.score, 100)}%` }} />
            </div>
            <p className="mt-1 text-xs text-slate-400">
              {Object.entries(o.breakdown)
                .map(([k, v]) => `${k}: ${v}`)
                .join(" | ")}
            </p>
          </li>
        ))}
      </ul>
    </div>
  );
}

function ResultView({ outcome }: { outcome: ReasoningOutcome }) {
  switch (outcome.kind) {
    case "rules":
      return <RulesView result={outcome.result} />;
    case "plan":
      return <PlanView result={outcome.result} />;
    case "schedule":
      return <ScheduleView result={outcome.result} />;
    case "decide":
      return <DecideView result={outcome.result} />;
  }
}

// ------------------------------------------------------------------ the panel

interface Props {
  token: string;
  onAuthExpired: () => void;
}

export default function ReasoningPanel({ token, onAuthExpired }: Props) {
  const [mode, setMode] = useState<ReasoningMode>("ask");
  const [question, setQuestion] = useState(SAMPLE_QUESTION);
  const [texts, setTexts] = useState<Record<DirectMode, string>>(EXAMPLES);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [direct, setDirect] = useState<ReasoningOutcome | null>(null);
  const [solved, setSolved] = useState<SolveResponse | null>(null);
  const [status, setStatus] = useState<ReasoningStatusInfo | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetchReasoningStatus(token)
      .then((st) => {
        if (!cancelled) setStatus(st);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 401) {
          onAuthExpired();
          return;
        }
        setError(err instanceof Error ? err.message : "Reasoning info load aagala");
      });
    return () => {
      cancelled = true;
    };
  }, [token, onAuthExpired]);

  function switchMode(next: ReasoningMode) {
    if (busy) return;
    setMode(next);
    setError(null);
    setDirect(null);
    setSolved(null);
  }

  async function onRun() {
    setError(null);
    setDirect(null);
    setSolved(null);

    let body: unknown = null;
    if (mode !== "ask") {
      try {
        body = JSON.parse(texts[mode]);
      } catch (err) {
        setError(`JSON sari illa: ${err instanceof Error ? err.message : "parse error"}`);
        return;
      }
    }

    const controller = new AbortController();
    abortRef.current = controller;
    setBusy(true);
    try {
      switch (mode) {
        case "ask":
          setSolved(
            await solveQuestion(token, { question: question.trim() }, controller.signal),
          );
          break;
        case "rules":
          setDirect({ kind: "rules", result: await runRules(token, body) });
          break;
        case "plan":
          setDirect({ kind: "plan", result: await runPlan(token, body) });
          break;
        case "schedule":
          setDirect({ kind: "schedule", result: await runSchedule(token, body) });
          break;
        case "decide":
          setDirect({ kind: "decide", result: await runDecide(token, body) });
          break;
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        setError("Stop pannitten. Backend innum model-ah mudikka try pannalaam.");
      } else if (err instanceof ApiError && err.status === 401) {
        onAuthExpired();
      } else {
        setError(err instanceof Error ? err.message : "Request fail aachu");
      }
    } finally {
      setBusy(false);
      abortRef.current = null;
    }
  }

  const canRun = mode === "ask" ? question.trim().length > 0 : texts[mode].trim().length > 0;

  return (
    <section className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
      <div role="group" aria-label="Reasoning mode" className="flex flex-wrap gap-2">
        {TABS.map((tab) => (
          <button
            key={tab.mode}
            type="button"
            onClick={() => switchMode(tab.mode)}
            aria-pressed={mode === tab.mode}
            disabled={busy}
            className={`rounded-lg border px-3 py-1 text-sm disabled:opacity-50 ${
              mode === tab.mode
                ? "border-indigo-500 bg-indigo-950 text-indigo-200"
                : "border-slate-700 hover:bg-slate-800"
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      <p className="text-xs text-slate-400">{HINTS[mode]}</p>

      {mode === "ask" ? (
        <div className="space-y-1">
          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            rows={4}
            maxLength={MAX_QUESTION}
            aria-label="Question"
            placeholder="Un question inga..."
            className="w-full resize-y rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm outline-none focus:border-indigo-500"
          />
          <p className="text-right text-xs text-slate-500">
            {question.length} / {MAX_QUESTION}
          </p>
        </div>
      ) : (
        <div className="space-y-1">
          <textarea
            value={texts[mode]}
            onChange={(e) => setTexts({ ...texts, [mode]: e.target.value })}
            rows={14}
            spellCheck={false}
            aria-label="Problem JSON"
            className="w-full resize-y rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs outline-none focus:border-indigo-500"
          />
          <button
            type="button"
            onClick={() => setTexts({ ...texts, [mode]: EXAMPLES[mode] })}
            disabled={busy}
            className="text-xs text-indigo-300 hover:underline disabled:opacity-50"
          >
            Example-ku reset
          </button>
        </div>
      )}

      {error && (
        <p role="alert" className="rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300">
          {error}
        </p>
      )}

      <div className="flex items-center gap-3">
        {busy && mode === "ask" ? (
          <button
            type="button"
            onClick={() => abortRef.current?.abort()}
            className="rounded-lg bg-red-700 px-4 py-2 text-sm font-medium hover:bg-red-600"
          >
            Stop
          </button>
        ) : (
          <button
            type="button"
            onClick={() => void onRun()}
            disabled={busy || !canRun}
            className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium hover:bg-indigo-500 disabled:opacity-50"
          >
            Run
          </button>
        )}
        <span className="text-sm text-slate-400" aria-live="polite">
          {busy && mode === "ask" && "Model yosikkudhu... (first time load aagum, slow)"}
          {busy && mode !== "ask" && "Solve aagudhu..."}
        </span>
      </div>

      {solved && (
        <div className="space-y-3 rounded-lg border border-slate-700 p-3">
          <p className="text-sm">
            <span className="font-medium text-indigo-300">{solved.kind}</span> problem-ah structure
            pannirukku. {solved.summary}
          </p>
          <ResultView outcome={solved} />
          <p className="text-xs text-slate-500">
            Provider: {solved.provider} | attempts: {solved.attempts} | {solved.elapsed_ms} ms
          </p>
          <details className="text-xs text-slate-400">
            <summary className="cursor-pointer">Model uruvaakkina problem (JSON)</summary>
            <pre className="mt-2 overflow-x-auto rounded bg-slate-900 p-2">
              {JSON.stringify(solved.problem, null, 2)}
            </pre>
          </details>
        </div>
      )}

      {direct && (
        <div className="rounded-lg border border-slate-700 p-3">
          <ResultView outcome={direct} />
        </div>
      )}

      {status && (
        <p className="text-xs text-slate-500">
          Limits: {status.limits.max_rules} rules, {status.limits.max_facts} facts,{" "}
          {status.limits.max_actions} actions, {status.limits.max_tasks} tasks,{" "}
          {status.limits.max_options} options, {status.limits.max_criteria} criteria. Engines
          pure Python, model illama work aagum (Ask mattum model use pannum).
        </p>
      )}
    </section>
  );
}