"use client";

import { useCallback, useEffect, useState } from "react";
import LineChart from "@/components/simulation/LineChart";
import ScenarioForm, { defaults, toScenario } from "@/components/simulation/ScenarioForm";
import { ApiError } from "@/lib/api";
import {
  cancelSimulation,
  deleteSimulation,
  exportToMlflow,
  exportToMlLab,
  fetchSimulationCatalog,
  fetchSimulations,
  rerunSimulation,
  startSimulation,
  type Kind,
  type Simulation,
  type SimulationCatalog,
} from "@/lib/simulationApi";

// Phase 35D: configure -> run -> chart and checks -> compare -> export

const FIELD = "w-full rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-sm";
const BUTTON =
  "rounded-lg border border-slate-700 px-3 py-1 text-sm hover:bg-slate-800 disabled:opacity-50";
const PRIMARY =
  "rounded-lg border border-indigo-500 bg-indigo-950 px-3 py-1 text-sm text-indigo-200 hover:bg-indigo-900 disabled:opacity-50";

const KINDS: { value: Kind; label: string }[] = [
  { value: "gridworld", label: "Gridworld (reinforcement learning)" },
  { value: "bandit", label: "Bandit (reinforcement learning)" },
  { value: "queue", label: "Server queue (load test)" },
  { value: "agent", label: "AI agent (needs a model, slow)" },
];

const MAX_COMPARE = 4;

export default function SimulationLab({
  token,
  onAuthExpired,
}: {
  token: string;
  onAuthExpired: () => void;
}) {
  const [catalog, setCatalog] = useState<SimulationCatalog | null>(null);
  const [runs, setRuns] = useState<Simulation[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [kind, setKind] = useState<Kind>("gridworld");
  const [values, setValues] = useState(() => defaults("gridworld"));
  const [name, setName] = useState("Experiment 1");
  const [seed, setSeed] = useState("1");
  const [repeats, setRepeats] = useState("3");
  const [maxSeconds, setMaxSeconds] = useState("30");
  const [maxCpu, setMaxCpu] = useState("30");
  const [maxSteps, setMaxSteps] = useState("500000");
  const [maxMemory, setMaxMemory] = useState("200");
  const [metric, setMetric] = useState("");
  const [op, setOp] = useState<">=" | "<=">(">=");
  const [target, setTarget] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const report = useCallback(
    (err: unknown) => {
      if (err instanceof ApiError && err.status === 401) {
        onAuthExpired();
        return;
      }
      if (err instanceof ApiError) {
        // Validation errors say which setting is wrong
        const list = Array.isArray(err.details)
          ? ": " +
            err.details
              .map((d: { loc?: unknown[]; msg?: string }) => `${d.loc?.at(-1)} ${d.msg}`)
              .join(" | ")
          : "";
        setError(err.message + list);
      } else {
        setError("Something went wrong");
      }
    },
    [onAuthExpired],
  );

  const refresh = useCallback(async () => {
    try {
      setRuns(await fetchSimulations(token));
    } catch (err) {
      report(err);
    }
  }, [token, report]);

  useEffect(() => {
    let cancelled = false;
    Promise.all([fetchSimulationCatalog(token), fetchSimulations(token)])
      .then(([newCatalog, newRuns]) => {
        if (cancelled) return;
        setCatalog(newCatalog);
        setRuns(newRuns);
      })
      .catch((err) => {
        if (!cancelled) report(err);
      });
    return () => {
      cancelled = true;
    };
  }, [token, report]);

  const running = runs.some((r) => r.status === "running");
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => void refresh(), 1000);
    return () => window.clearInterval(timer);
  }, [running, refresh]);

  async function act(work: () => Promise<unknown>) {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await work();
    } catch (err) {
      report(err);
    }
    await refresh();
    setBusy(false);
  }

  const start = () =>
    act(async () => {
      const made = await startSimulation(token, {
        name: name.trim() || "Experiment",
        scenario: toScenario(kind, values),
        seed: Number(seed),
        repeats: Number(repeats),
        limits: {
          max_seconds: Number(maxSeconds),
          max_cpu_seconds: Number(maxCpu),
          max_steps: Number(maxSteps),
          max_memory_mb: Number(maxMemory),
        },
        expect: metric && target.trim() ? [{ metric, op, value: Number(target) }] : [],
      });
      setSelectedId(made.id);
    });

  if (!catalog) {
    return <p className="text-sm text-slate-400">{error || "Loading..."}</p>;
  }

  const selected = runs.find((r) => r.id === selectedId) ?? null;
  const compared = runs.filter((r) => compareIds.includes(r.id) && r.status === "done");
  const comparedMetrics = [...new Set(compared.flatMap((r) => Object.keys(r.result.summary ?? {})))];

  const limitField = (label: string, value: string, set: (v: string) => void) => (
    <label className="flex flex-col gap-1 text-xs text-slate-400">
      {label}
      <input className={FIELD} value={value} onChange={(e) => set(e.target.value)} />
    </label>
  );

  return (
    <div className="flex flex-col gap-3">
      <p className="rounded-lg border border-amber-700 bg-amber-950 p-2 text-xs text-amber-200">
        {catalog.note}
      </p>
      <div className="grid gap-4 md:grid-cols-[20rem_1fr]">
        <aside className="flex flex-col gap-2">
          <label className="flex flex-col gap-1 text-xs text-slate-400">
            Scenario
            <select
              className={FIELD}
              value={kind}
              onChange={(e) => {
                const next = e.target.value as Kind;
                setKind(next);
                setValues(defaults(next));
                setMetric("");
              }}
            >
              {KINDS.map((k) => (
                <option key={k.value} value={k.value}>{k.label}</option>
              ))}
            </select>
          </label>
          {limitField("Name", name, setName)}
          <ScenarioForm kind={kind} values={values} onChange={setValues} />
          <div className="grid grid-cols-2 gap-2">
            {limitField("Seed", seed, setSeed)}
            {limitField("Repeats (1-10)", repeats, setRepeats)}
            {limitField("Max seconds", maxSeconds, setMaxSeconds)}
            {limitField("Max CPU seconds", maxCpu, setMaxCpu)}
            {limitField("Max steps", maxSteps, setMaxSteps)}
            {limitField("Max memory MB", maxMemory, setMaxMemory)}
          </div>
          <fieldset className="flex gap-2">
            <legend className="text-xs text-slate-400">Behaviour test (optional)</legend>
            <select aria-label="Test metric" className={FIELD} value={metric} onChange={(e) => setMetric(e.target.value)}>
              <option value="">No test</option>
              {catalog.metrics[kind].map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
            <select aria-label="Test operator" className={FIELD} value={op} onChange={(e) => setOp(e.target.value as ">=" | "<=")}>
              <option value=">=">&gt;=</option>
              <option value="<=">&lt;=</option>
            </select>
            <input aria-label="Test value" className={FIELD} value={target} onChange={(e) => setTarget(e.target.value)} />
          </fieldset>
          <button type="button" className={PRIMARY} disabled={busy || running} onClick={start}>
            {running ? "Running..." : "Run simulation"}
          </button>

          <h2 className="mt-2 text-sm font-semibold">History</h2>
          {runs.length === 0 && <p className="text-xs text-slate-500">No runs yet.</p>}
          <ul className="flex flex-col gap-1">
            {runs.map((r) => (
              <li key={r.id} className="flex items-center gap-2">
                <input
                  type="checkbox"
                  aria-label={`Compare ${r.config.name}`}
                  checked={compareIds.includes(r.id)}
                  disabled={
                    r.status !== "done" ||
                    (!compareIds.includes(r.id) && compareIds.length >= MAX_COMPARE)
                  }
                  onChange={(e) =>
                    setCompareIds(
                      e.target.checked
                        ? [...compareIds, r.id]
                        : compareIds.filter((id) => id !== r.id),
                    )
                  }
                />
                <button
                  type="button"
                  onClick={() => setSelectedId(r.id)}
                  className={`min-w-0 flex-1 rounded-lg border px-2 py-1 text-left text-sm ${
                    r.id === selectedId
                      ? "border-indigo-500 bg-indigo-950"
                      : "border-slate-800 hover:bg-slate-900"
                  }`}
                >
                  <span className="block truncate">{r.config.name}</span>
                  <span className="text-xs text-slate-400">
                    {r.config.scenario.kind}, seed {r.config.seed}, {r.status}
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
          {notice && <p role="status" className="text-sm text-emerald-300">{notice}</p>}

          {compared.length > 1 && (
            <div className="overflow-x-auto rounded-xl border border-slate-800 p-3">
              <h2 className="mb-2 text-sm font-semibold">Comparison (simulated medians)</h2>
              <table className="w-full text-left text-sm">
                <thead className="text-xs text-slate-400">
                  <tr>
                    <th className="pr-3">Metric</th>
                    {compared.map((r) => (
                      <th key={r.id} className="pr-3">
                        {r.config.name} ({r.config.scenario.kind}, seed {r.config.seed})
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {comparedMetrics.map((m) => (
                    <tr key={m} className="border-t border-slate-800">
                      <td className="pr-3">{m}</td>
                      {compared.map((r) => (
                        <td key={r.id} className="pr-3">{r.result.summary?.[m]?.median ?? "-"}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {!selected && <p className="text-sm text-slate-400">Run a simulation or choose one.</p>}
          {selected && (
            <>
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-sm">
                  {selected.config.name}: {selected.status}
                </span>
                {selected.status === "running" ? (
                  <button type="button" className={BUTTON} onClick={() => act(() => cancelSimulation(token, selected.id))}>
                    Cancel
                  </button>
                ) : (
                  <>
                    <button
                      type="button"
                      className={BUTTON}
                      disabled={busy || running}
                      onClick={() => act(async () => setSelectedId((await rerunSimulation(token, selected.id)).id))}
                    >
                      Run again (same seed)
                    </button>
                    {selected.status === "done" && (
                      <>
                        <button
                          type="button"
                          className={BUTTON}
                          disabled={busy}
                          onClick={() =>
                            act(async () => {
                              const made = await exportToMlLab(token, selected.id);
                              setNotice(`Sent to ML Lab: ${made.name}`);
                            })
                          }
                        >
                          Send to ML Lab
                        </button>
                        <button
                          type="button"
                          className={BUTTON}
                          disabled={busy}
                          onClick={() =>
                            act(async () => {
                              await exportToMlflow(token, selected.id);
                              setNotice("Logged to MLflow");
                            })
                          }
                        >
                          Log to MLflow
                        </button>
                      </>
                    )}
                    <button type="button" className={BUTTON} disabled={busy} onClick={() => act(() => deleteSimulation(token, selected.id))}>
                      Delete
                    </button>
                  </>
                )}
              </div>
              {selected.error && <p className="text-sm text-amber-300">{selected.error}</p>}

              {selected.result.summary && (
                <>
                  {selected.result.checks?.map((c) => (
                    <p key={c.metric} className={`text-sm ${c.passed ? "text-emerald-300" : "text-red-300"}`}>
                      Test {c.metric} {c.op} {c.value}: {c.passed ? "passed" : "failed"} (got {c.actual})
                    </p>
                  ))}
                  <table className="w-full text-left text-sm">
                    <thead className="text-xs text-slate-400">
                      <tr>
                        <th>Metric</th>
                        <th>Median</th>
                        <th>Lowest</th>
                        <th>Highest</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(selected.result.summary).map(([key, stat]) => (
                        <tr key={key} className="border-t border-slate-800">
                          <td>{key}</td>
                          <td>{stat.median}</td>
                          <td>{stat.min}</td>
                          <td>{stat.max}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {selected.result.series && <LineChart {...selected.result.series} />}
                  <p className="text-xs text-slate-500">
                    {selected.result.fingerprint
                      ? `Fingerprint ${selected.result.fingerprint}: the same settings and seed give the same one.`
                      : "A language model does not repeat exactly, so there is no fingerprint."}
                  </p>
                </>
              )}
            </>
          )}
        </section>
      </div>
    </div>
  );
}