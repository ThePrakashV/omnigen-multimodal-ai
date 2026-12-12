"use client";

import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type FormEvent,
} from "react";
import {
  ApiError,
  fetchAgentStatus,
  fetchTeamStatus,
  runAgent,
  runTeam,
} from "@/lib/api";
import { useAgentEvents } from "@/hooks/useAgentEvents";
import type {
  AgentFrame,
  AgentFrameState,
  AgentRunBody,
  AgentRunResult,
  AgentStatusInfo,
  TeamRunResult,
  TeamStatusInfo,
} from "@/lib/agentTypes";
import type { ConnectionStatus } from "@/lib/types";

interface Props {
  token: string;
  // Called when the backend says the login token is no longer valid.
  onAuthExpired: () => void;
}

type Mode = "single" | "team";

type RunResult =
  | { kind: "single"; data: AgentRunResult }
  | { kind: "team"; data: TeamRunResult };

// Same limits as the backend (Phase 12A and 12B).
const MAX_QUESTION = 2000;
const MAX_STEPS_LIMIT = 8;
const MAX_ROUNDS_LIMIT = 3;
const RESEARCHER_STEPS_LIMIT = 5;
const MAX_LIVE_EVENTS = 100;

const STATUS_BADGE: Record<ConnectionStatus, { label: string; cls: string }> = {
  connecting: { label: "Connecting...", cls: "bg-amber-950 text-amber-300" },
  open: { label: "Live", cls: "bg-emerald-950 text-emerald-300" },
  reconnecting: { label: "Reconnecting...", cls: "bg-amber-950 text-amber-300" },
  replaced: { label: "Replaced", cls: "bg-red-950 text-red-300" },
};

const STATE_CLASS: Record<AgentFrameState, string> = {
  started: "text-sky-300",
  thinking: "text-slate-300",
  tool_call: "text-amber-300",
  observation: "text-emerald-300",
  done: "text-emerald-400",
  error: "text-red-300",
};

const STOP_LABEL: Record<string, string> = {
  final: "Final answer",
  max_steps: "Step limit",
  max_rounds: "Round limit",
  fallback: "Fallback (model format thappu)",
};

function range(count: number): number[] {
  return Array.from({ length: count }, (_, i) => i + 1);
}

function seconds(ms: number): string {
  return `${(ms / 1000).toFixed(1)} s`;
}

export default function AgentStudio({ token, onAuthExpired }: Props) {
  const [mode, setMode] = useState<Mode>("single");
  const [question, setQuestion] = useState("");
  const [maxSteps, setMaxSteps] = useState(5);
  const [maxRounds, setMaxRounds] = useState(2);
  const [researcherSteps, setResearcherSteps] = useState(3);
  // null means "all tools"
  const [selectedTools, setSelectedTools] = useState<string[] | null>(null);

  const [agentInfo, setAgentInfo] = useState<AgentStatusInfo | null>(null);
  const [teamInfo, setTeamInfo] = useState<TeamStatusInfo | null>(null);
  const [infoError, setInfoError] = useState<string | null>(null);

  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [events, setEvents] = useState<AgentFrame[]>([]);
  const [result, setResult] = useState<RunResult | null>(null);

  // Frames are shown only while a run of this page is active.
  const runningRef = useRef(false);

  const handleError = useCallback(
    (err: unknown, fallback: string) => {
      if (err instanceof ApiError && err.status === 401) {
        onAuthExpired();
        return;
      }
      setError(err instanceof Error ? err.message : fallback);
    },
    [onAuthExpired],
  );

  // Load the tool list and the limits. setState happens only inside promise callbacks.
  useEffect(() => {
    let cancelled = false;
    Promise.all([fetchAgentStatus(token), fetchTeamStatus(token)])
      .then(([agent, team]) => {
        if (cancelled) return;
        setAgentInfo(agent);
        setTeamInfo(team);
        setInfoError(null);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 401) {
          onAuthExpired();
          return;
        }
        setInfoError(
          err instanceof Error ? err.message : "Agent status load aagala",
        );
      });
    return () => {
      cancelled = true;
    };
  }, [token, onAuthExpired]);

  // A frame from the WebSocket (an event, not an effect).
  const handleFrame = useCallback((frame: AgentFrame) => {
    if (!runningRef.current) return;
    setEvents((prev) => [...prev.slice(-(MAX_LIVE_EVENTS - 1)), frame]);
  }, []);

  const { status: wsStatus, reconnect } = useAgentEvents({
    token,
    onAuthExpired,
    onEvent: handleFrame,
  });

  const toolNames = agentInfo?.tools.map((t) => t.name) ?? [];
  const activeTools = selectedTools ?? toolNames;

  function toggleTool(name: string) {
    const next = activeTools.includes(name)
      ? activeTools.filter((n) => n !== name)
      : [...activeTools, name];
    if (next.length === 0) return; // at least one tool must stay on
    setSelectedTools(next.length === toolNames.length ? null : next);
  }

  async function onSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const text = question.trim();
    if (!text || running) return;

    setRunning(true);
    runningRef.current = true;
    setError(null);
    setResult(null);
    setEvents([]);
    try {
      if (mode === "single") {
        const body: AgentRunBody = { question: text, max_steps: maxSteps };
        if (selectedTools !== null) body.tools = selectedTools;
        const data = await runAgent(token, body);
        setResult({ kind: "single", data });
      } else {
        const data = await runTeam(token, {
          question: text,
          max_rounds: maxRounds,
          researcher_steps: researcherSteps,
        });
        setResult({ kind: "team", data });
      }
    } catch (err) {
      handleError(err, "Agent run aagala");
    } finally {
      runningRef.current = false;
      setRunning(false);
    }
  }

  const badge = STATUS_BADGE[wsStatus];
  const limitSeconds =
    mode === "single" ? agentInfo?.timeout_seconds : teamInfo?.timeout_seconds;
  const steps = result?.data.steps ?? [];

  return (
    <div className="flex flex-col gap-4">
      {/* Mode and connection */}
      <section className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
        <div className="flex gap-2">
          {(["single", "team"] as const).map((m) => (
            <button
              key={m}
              type="button"
              disabled={running}
              onClick={() => setMode(m)}
              className={`rounded-lg border px-3 py-1 text-sm disabled:opacity-50 ${
                mode === m
                  ? "border-indigo-500 bg-indigo-950 text-indigo-200"
                  : "border-slate-700 hover:bg-slate-800"
              }`}
            >
              {m === "single" ? "Single agent" : "Team (3 agents)"}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2 text-xs">
          <span className={`rounded-full px-2 py-0.5 ${badge.cls}`}>
            {badge.label}
          </span>
          {wsStatus === "replaced" && (
            <button
              type="button"
              onClick={reconnect}
              className="rounded border border-slate-700 px-2 py-0.5 hover:bg-slate-800"
            >
              Reconnect
            </button>
          )}
        </div>
      </section>

      {infoError && (
        <p className="rounded-lg border border-red-900 bg-red-950/40 p-3 text-sm text-red-300">
          {infoError}
        </p>
      )}

      {/* Question form */}
      <form
        onSubmit={onSubmit}
        className="flex flex-col gap-3 rounded-2xl border border-slate-800 bg-slate-900/40 p-4"
      >
        <p className="text-xs text-slate-400">
          {mode === "single"
            ? "Oru agent yosichu, tools use panni, answer tharum."
            : "Supervisor yaar work pannanum nu decide pannum: researcher facts thedum, writer answer ezhudhum."}
        </p>

        <textarea
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          maxLength={MAX_QUESTION}
          rows={3}
          disabled={running}
          placeholder="Example: What is 25 * 18 + 4? Use the calculator."
          className="w-full resize-y rounded-lg border border-slate-700 bg-slate-950 p-3 text-sm outline-none focus:border-indigo-500 disabled:opacity-60"
        />

        <div className="flex flex-wrap items-end gap-4 text-sm">
          {mode === "single" ? (
            <label className="flex flex-col gap-1 text-xs text-slate-400">
              Max steps
              <select
                value={maxSteps}
                disabled={running}
                onChange={(e) => setMaxSteps(Number(e.target.value))}
                className="rounded-lg border border-slate-700 bg-slate-950 p-2 text-sm text-slate-100"
              >
                {range(MAX_STEPS_LIMIT).map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </select>
            </label>
          ) : (
            <>
              <label className="flex flex-col gap-1 text-xs text-slate-400">
                Research rounds
                <select
                  value={maxRounds}
                  disabled={running}
                  onChange={(e) => setMaxRounds(Number(e.target.value))}
                  className="rounded-lg border border-slate-700 bg-slate-950 p-2 text-sm text-slate-100"
                >
                  {range(MAX_ROUNDS_LIMIT).map((n) => (
                    <option key={n} value={n}>
                      {n}
                    </option>
                  ))}
                </select>
              </label>
              <label className="flex flex-col gap-1 text-xs text-slate-400">
                Researcher steps
                <select
                  value={researcherSteps}
                  disabled={running}
                  onChange={(e) => setResearcherSteps(Number(e.target.value))}
                  className="rounded-lg border border-slate-700 bg-slate-950 p-2 text-sm text-slate-100"
                >
                  {range(RESEARCHER_STEPS_LIMIT).map((n) => (
                    <option key={n} value={n}>
                      {n}
                    </option>
                  ))}
                </select>
              </label>
            </>
          )}

          <button
            type="submit"
            disabled={running || question.trim() === ""}
            className="ml-auto rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium hover:bg-indigo-500 disabled:opacity-50"
          >
            {running ? "Working..." : "Run"}
          </button>
        </div>

        {mode === "single" && toolNames.length > 0 && (
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="text-slate-400">Tools:</span>
            {agentInfo?.tools.map((tool) => {
              const on = activeTools.includes(tool.name);
              return (
                <label
                  key={tool.name}
                  title={tool.description}
                  className={`cursor-pointer rounded-full border px-2 py-0.5 ${
                    on
                      ? "border-indigo-500 bg-indigo-950 text-indigo-200"
                      : "border-slate-700 text-slate-400"
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={on}
                    disabled={running}
                    onChange={() => toggleTool(tool.name)}
                    className="sr-only"
                  />
                  {tool.name}
                </label>
              );
            })}
          </div>
        )}

        {mode === "team" && teamInfo && (
          <ul className="flex flex-wrap gap-2 text-xs text-slate-400">
            {teamInfo.agents.map((a) => (
              <li
                key={a.name}
                title={a.description}
                className="rounded-full border border-slate-700 px-2 py-0.5"
              >
                {a.name}
              </li>
            ))}
          </ul>
        )}

        <p className="text-xs text-slate-500">
          CPU laptop-la oru run 10 s to 1 min aagalaam (limit{" "}
          {limitSeconds ? `${limitSeconds} s` : "..."}). Oru nerathula oru run
          mattum.
        </p>
      </form>

      {error && (
        <p className="rounded-lg border border-red-900 bg-red-950/40 p-3 text-sm text-red-300">
          {error}
        </p>
      )}

      {/* Live status */}
      {(running || events.length > 0) && (
        <section className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
          <h2 className="mb-2 text-sm font-semibold">Live status</h2>
          {running && wsStatus !== "open" && (
            <p className="mb-2 text-xs text-amber-300">
              Live connection illa. Final result varum bodhu paarkalaam.
            </p>
          )}
          {events.length === 0 && running && (
            <p className="text-xs text-slate-400">Start aagudhu...</p>
          )}
          <ol className="flex max-h-56 flex-col gap-1 overflow-y-auto text-xs">
            {events.map((f, i) => (
              <li key={i} className={STATE_CLASS[f.state] ?? "text-slate-300"}>
                <span className="mr-2 rounded bg-slate-800 px-1.5 py-0.5 text-slate-300">
                  {f.agent ?? "agent"}
                </span>
                <span className="mr-2 font-medium">{f.state}</span>
                {f.message}
              </li>
            ))}
          </ol>
        </section>
      )}

      {/* Result */}
      {result && (
        <section className="flex flex-col gap-3 rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <h2 className="mr-auto text-sm font-semibold">Answer</h2>
            <span className="rounded-full bg-slate-800 px-2 py-0.5">
              {STOP_LABEL[result.data.stopped] ?? result.data.stopped}
            </span>
            <span className="rounded-full bg-slate-800 px-2 py-0.5">
              {result.data.provider}
            </span>
            <span className="rounded-full bg-slate-800 px-2 py-0.5">
              {seconds(result.data.elapsed_ms)}
            </span>
          </div>

          <p className="whitespace-pre-wrap rounded-lg bg-slate-950 p-3 text-sm">
            {result.data.answer}
          </p>

          {result.kind === "team" && (
            <details open className="text-sm">
              <summary className="cursor-pointer text-slate-300">
                Team trace ({result.data.trace.length})
              </summary>
              <ol className="mt-2 flex flex-col gap-1 text-xs">
                {result.data.trace.map((t, i) => (
                  <li key={i}>
                    <span className="mr-2 rounded bg-slate-800 px-1.5 py-0.5">
                      {t.agent} (round {t.round})
                    </span>
                    <span className="text-slate-300">{t.detail}</span>
                  </li>
                ))}
              </ol>
            </details>
          )}

          <details open={steps.length > 0} className="text-sm">
            <summary className="cursor-pointer text-slate-300">
              Tool steps ({steps.length})
            </summary>
            {steps.length === 0 ? (
              <p className="mt-2 text-xs text-slate-400">
                Tool use aagala. Model direct-ah answer pannuchu.
              </p>
            ) : (
              <ol className="mt-2 flex flex-col gap-2 text-xs">
                {steps.map((s) => (
                  <li
                    key={s.step}
                    className="rounded-lg border border-slate-800 bg-slate-950 p-2"
                  >
                    <div className="text-amber-300">
                      {s.step}. {s.tool}
                    </div>
                    <div className="text-slate-400">
                      Input: <span className="text-slate-200">{s.input}</span>
                    </div>
                    <div className="whitespace-pre-wrap break-words text-slate-400">
                      Output:{" "}
                      <span className="text-slate-200">{s.output}</span>
                    </div>
                  </li>
                ))}
              </ol>
            )}
          </details>
        </section>
      )}
    </div>
  );
}