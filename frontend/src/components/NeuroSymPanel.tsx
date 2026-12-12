"use client";

import { useEffect, useRef, useState } from "react";
import { ApiError } from "@/lib/api";
import {
  fetchNeuroStatus,
  runBayesCompare,
  runBayesQuery,
  runBelief,
  runBootstrap,
  runCausal,
  runDiscover,
  runGenerate,
  runHypotheses,
  runProbDecide,
  runRate,
  runRulesConfidence,
  runUtility,
  solveNeuro,
} from "@/lib/neurosymApi";
import { csvToColumns, mergeColumns } from "@/lib/neurosymCsv";
import {
  COLUMN_MODES,
  EXAMPLES,
  HINTS,
  MAX_QUESTION,
  SAMPLE_QUESTION,
  TABS,
} from "@/lib/neurosymExamples";
import type {
  BayesCompareResult,
  BayesQueryResult,
  BeliefResult,
  CausalResult,
  Confidence,
  DirectMode,
  DiscoverResult,
  EvidenceLevel,
  GraphEdge,
  Hypothesis,
  IntervalResult,
  NeuroMode,
  NeuroOutcome,
  NeuroStatus,
  ProbDecideResult,
  RulesConfResult,
  SolveResult,
  UtilityResult,
  Verdict,
} from "@/lib/neurosymTypes";

const NOT_PROVEN_TEXT =
  "Idhu proof illa. Correlation = causation illa. Candidates / assumptions-ah mattum paaru, experiment-oda confirm pannu.";

const LEVEL_STYLE: Record<EvidenceLevel, { label: string; cls: string }> = {
  association_only: {
    label: "Association only",
    cls: "border-amber-600 bg-amber-950 text-amber-200",
  },
  causal_hypothesis: {
    label: "Causal hypothesis",
    cls: "border-sky-600 bg-sky-950 text-sky-200",
  },
  adjusted_observational: {
    label: "Adjusted observational",
    cls: "border-indigo-500 bg-indigo-950 text-indigo-200",
  },
  experimental: {
    label: "Experiment-backed",
    cls: "border-emerald-600 bg-emerald-950 text-emerald-200",
  },
};

const VERDICT_STYLE: Record<Verdict, { label: string; cls: string }> = {
  untested: { label: "Untested", cls: "border-slate-600 bg-slate-900 text-slate-300" },
  association_found: {
    label: "Association found",
    cls: "border-sky-600 bg-sky-950 text-sky-200",
  },
  no_association: {
    label: "No association after checks",
    cls: "border-amber-600 bg-amber-950 text-amber-200",
  },
  contradicts_graph: {
    label: "Contradicts graph",
    cls: "border-red-600 bg-red-950 text-red-200",
  },
};

function pct(value: number): string {
  return `${Math.round(value * 100)}%`;
}

function fmt(value: number | null): string {
  return value === null ? "-" : value.toFixed(3);
}

// ------------------------------------------------------------ shared pieces

function LevelBadge({ level }: { level: EvidenceLevel }) {
  const style = LEVEL_STYLE[level];
  return (
    <span className={`rounded-full border px-2 py-0.5 text-xs ${style.cls}`}>{style.label}</span>
  );
}

function ConfidenceBox({ confidence }: { confidence: Confidence }) {
  return (
    <div className="space-y-1 rounded-lg border border-slate-700 px-3 py-2">
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <LevelBadge level={confidence.evidence_level} />
        <span className="text-slate-300">
          Confidence {confidence.score.toFixed(2)} ({confidence.label}), max for this level{" "}
          {confidence.cap.toFixed(2)}
        </span>
      </div>
      <div className="h-2 rounded bg-slate-800">
        <div
          className="h-2 rounded bg-indigo-500"
          style={{ width: `${Math.min(confidence.score, 1) * 100}%` }}
        />
      </div>
      <details className="text-xs text-slate-400">
        <summary className="cursor-pointer">Caveats ({confidence.caveats.length})</summary>
        <ul className="mt-1 list-disc space-y-1 pl-5">
          {confidence.caveats.map((c, i) => (
            <li key={`${i}-${c}`}>{c}</li>
          ))}
        </ul>
      </details>
    </div>
  );
}

function ListBox({ title, items, tone }: { title: string; items: string[]; tone?: "warn" }) {
  if (items.length === 0) return null;
  return (
    <details open={tone === "warn"} className="text-xs text-slate-400">
      <summary className={`cursor-pointer ${tone === "warn" ? "text-amber-300" : ""}`}>
        {title} ({items.length})
      </summary>
      <ul className="mt-1 list-disc space-y-1 pl-5">
        {items.map((item, i) => (
          <li key={`${i}-${item}`}>{item}</li>
        ))}
      </ul>
    </details>
  );
}

function Bars({
  values,
  barClass,
}: {
  values: Record<string, number>;
  barClass: string;
}) {
  return (
    <div className="space-y-1">
      {Object.entries(values).map(([state, value]) => (
        <div key={state} className="flex items-center gap-2 text-xs">
          <span className="w-20 shrink-0 truncate text-slate-300" title={state}>
            {state}
          </span>
          <div className="h-3 flex-1 rounded bg-slate-900">
            <div
              className={`h-3 rounded ${barClass}`}
              style={{ width: `${Math.min(Math.max(value, 0), 1) * 100}%` }}
            />
          </div>
          <span className="w-12 shrink-0 text-right text-slate-300">{pct(value)}</span>
        </div>
      ))}
    </div>
  );
}

function shortName(name: string): string {
  return name.length > 8 ? `${name.slice(0, 7)}.` : name;
}

function GraphView({ nodes, edges }: { nodes: string[]; edges: GraphEdge[] }) {
  if (nodes.length === 0) return null;
  const width = 320;
  const height = 240;
  const cx = width / 2;
  const cy = height / 2;
  const ring = 84;
  const radius = 22;
  const position = new Map<string, { x: number; y: number }>();
  nodes.forEach((name, i) => {
    const angle = (2 * Math.PI * i) / nodes.length - Math.PI / 2;
    position.set(name, {
      x: nodes.length === 1 ? cx : cx + ring * Math.cos(angle),
      y: nodes.length === 1 ? cy : cy + ring * Math.sin(angle),
    });
  });
  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label="Graph of variables and relationships"
      className="mx-auto w-full max-w-sm rounded-lg bg-slate-900"
    >
      <defs>
        <marker
          id="neuro-arrow"
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto"
        >
          <path d="M 0 0 L 10 5 L 0 10 z" className="fill-slate-300" />
        </marker>
      </defs>
      {edges.map((edge, i) => {
        const from = position.get(edge.a);
        const to = position.get(edge.b);
        if (!from || !to) return null;
        const dx = to.x - from.x;
        const dy = to.y - from.y;
        const length = Math.hypot(dx, dy) || 1;
        const ux = dx / length;
        const uy = dy / length;
        return (
          <line
            key={`${edge.a}-${edge.b}-${i}`}
            x1={from.x + ux * radius}
            y1={from.y + uy * radius}
            x2={to.x - ux * (radius + (edge.directed ? 3 : 0))}
            y2={to.y - uy * (radius + (edge.directed ? 3 : 0))}
            className="stroke-slate-400"
            strokeWidth={1.5}
            markerEnd={edge.directed ? "url(#neuro-arrow)" : undefined}
          />
        );
      })}
      {nodes.map((name) => {
        const p = position.get(name);
        if (!p) return null;
        return (
          <g key={name}>
            <title>{name}</title>
            <circle cx={p.x} cy={p.y} r={radius} className="fill-slate-800 stroke-indigo-400" />
            <text
              x={p.x}
              y={p.y}
              textAnchor="middle"
              dominantBaseline="middle"
              className="fill-slate-100"
              fontSize={9}
            >
              {shortName(name)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function uniqueNodes(edges: GraphEdge[]): string[] {
  const names: string[] = [];
  for (const edge of edges) {
    if (!names.includes(edge.a)) names.push(edge.a);
    if (!names.includes(edge.b)) names.push(edge.b);
  }
  return names;
}

// ---------------------------------------------------------------- result views

function CausalView({ result, graph }: { result: CausalResult; graph: GraphEdge[] }) {
  return (
    <div className="space-y-3 text-sm">
      <p className="text-slate-300">{result.statement}</p>
      <GraphView nodes={uniqueNodes(graph)} edges={graph} />
      <ul className="space-y-1">
        <li>
          Effect {result.treatment} {"->"} {result.outcome} possible:{" "}
          <span className="font-medium">{result.effect_possible ? "yes" : "no"}</span>
        </li>
        <li>
          Adjust for:{" "}
          <span className="font-medium text-emerald-300">
            {result.adjustment_set.length > 0 ? result.adjustment_set.join(", ") : "nothing needed"}
          </span>
          {!result.valid && <span className="ml-2 text-red-300">(no valid set found)</span>}
        </li>
        <li>Confounders (common causes): {result.confounders.join(", ") || "none"}</li>
        <li>Mediators (on the path): {result.mediators.join(", ") || "none"}</li>
      </ul>
      {result.independence.length > 0 && (
        <div className="space-y-1">
          {result.independence.map((q, i) => (
            <p key={`${q.x}-${q.y}-${i}`} className="rounded-lg bg-slate-900 px-3 py-2 text-xs">
              {q.x} and {q.y}
              {q.given.length > 0 ? ` given ${q.given.join(", ")}` : ""}:{" "}
              <span className={q.separated ? "text-emerald-300" : "text-amber-300"}>
                {q.separated ? "separated (no open path)" : "NOT separated (a path is open)"}
              </span>
            </p>
          ))}
        </div>
      )}
      <ListBox title="Notes" items={result.notes} />
      <ListBox title="Assumptions" items={result.assumptions} tone="warn" />
      <ConfidenceBox confidence={result.confidence} />
    </div>
  );
}

function CompareView({ result }: { result: BayesCompareResult }) {
  return (
    <div className="space-y-3 text-sm">
      <p className={result.differs ? "text-amber-300" : "text-emerald-300"}>{result.statement}</p>
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="space-y-1 rounded-lg bg-slate-900 p-3">
          <p className="text-xs font-medium text-slate-300">
            SEE {result.treatment}={result.state} (association)
          </p>
          <Bars values={result.observe} barClass="bg-amber-500" />
        </div>
        <div className="space-y-1 rounded-lg bg-slate-900 p-3">
          <p className="text-xs font-medium text-slate-300">
            SET {result.treatment}={result.state} (intervention)
          </p>
          <Bars values={result.do} barClass="bg-emerald-500" />
        </div>
      </div>
      <p className="text-xs text-slate-500">
        Target: {result.target}. Largest gap: {result.gap}.
      </p>
    </div>
  );
}

function QueryView({ result }: { result: BayesQueryResult }) {
  const seen = Object.entries(result.evidence).map(([k, v]) => `${k}=${v}`);
  const set = Object.entries(result.do).map(([k, v]) => `${k}=${v}`);
  return (
    <div className="space-y-3 text-sm">
      <p className="text-slate-300">{result.statement}</p>
      <p className="text-xs text-slate-400">
        Target: {result.target}. Seen: {seen.join(", ") || "nothing"}. Set: {set.join(", ") || "nothing"}.
      </p>
      <Bars values={result.distribution} barClass="bg-indigo-500" />
    </div>
  );
}

function IntervalView({ result }: { result: IntervalResult }) {
  return (
    <div className="space-y-2 text-sm">
      <p className="text-slate-300">{result.statement}</p>
      <p>
        Estimate <span className="font-medium">{result.estimate}</span>, interval [{result.low},{" "}
        {result.high}], width {result.width}
      </p>
      <p className="text-xs text-slate-500">
        Level {pct(result.level)}, n = {result.n}
      </p>
    </div>
  );
}

function BeliefView({ result }: { result: BeliefResult }) {
  return (
    <div className="space-y-3 text-sm">
      <p className="text-slate-300">{result.statement}</p>
      <Bars values={{ prior: result.prior, posterior: result.posterior }} barClass="bg-indigo-500" />
      <ol className="space-y-1">
        {result.steps.map((s, i) => (
          <li key={`${s.evidence}-${i}`} className="rounded-lg bg-slate-900 px-3 py-2 text-xs">
            {s.evidence}: ratio {s.likelihood_ratio} {"->"} {pct(s.probability_after)}
          </li>
        ))}
      </ol>
      <ListBox title="Assumptions" items={result.assumptions} tone="warn" />
    </div>
  );
}

function UtilityView({ result }: { result: UtilityResult }) {
  return (
    <div className="space-y-3 text-sm">
      <p className="text-slate-300">{result.statement}</p>
      <ul className="space-y-1">
        {result.ranking.map((r) => (
          <li key={r.name} className="flex justify-between rounded-lg bg-slate-900 px-3 py-2">
            <span>{r.name}</span>
            <span className="font-medium">{r.expected_utility}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function DiscoverView({ result }: { result: DiscoverResult }) {
  return (
    <div className="space-y-3 text-sm">
      <p className="text-amber-300">{result.statement}</p>
      <GraphView nodes={result.variables} edges={result.edges} />
      <ul className="space-y-2">
        {result.edges.map((e, i) => (
          <li key={`${e.a}-${e.b}-${i}`} className="rounded-lg bg-slate-900 px-3 py-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-medium">
                {e.a} {e.directed ? "->" : "---"} {e.b}
              </span>
              <LevelBadge level={e.evidence_level} />
              <span className="text-xs text-slate-400">raw correlation {e.correlation}</span>
            </div>
            <p className="mt-1 text-xs text-slate-400">{e.note}</p>
          </li>
        ))}
        {result.edges.length === 0 && (
          <li className="text-slate-400">Entha relationship-um kedaikkala.</li>
        )}
      </ul>
      <ListBox title="Warnings" items={result.warnings} tone="warn" />
      <ListBox title="Assumptions" items={result.assumptions} tone="warn" />
      <ConfidenceBox confidence={result.confidence} />
      <p className="text-xs text-slate-500">
        Rows {result.n_rows}, tests {result.tests_run}, alpha {result.alpha}
        {result.limit_reached ? ", test limit reached" : ""}
      </p>
    </div>
  );
}

function HypothesisCard({ item }: { item: Hypothesis }) {
  const verdict = VERDICT_STYLE[item.verdict];
  return (
    <li className="space-y-2 rounded-lg border border-slate-700 p-3">
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-medium">
          {item.cause} {"->"} {item.effect}
        </span>
        <span className={`rounded-full border px-2 py-0.5 text-xs ${verdict.cls}`}>{verdict.label}</span>
      </div>
      {item.mechanism && <p className="text-xs text-slate-400">Idea: {item.mechanism}</p>}
      {item.correlation !== null && (
        <p className="text-xs text-slate-300">
          Raw correlation {fmt(item.correlation)} (95% interval {fmt(item.ci_low)} to{" "}
          {fmt(item.ci_high)}, p = {fmt(item.p_value)})
        </p>
      )}
      {item.adjusted_correlation !== null && (
        <p className="text-xs text-slate-300">
          After adjusting for {item.adjustment_set.join(", ") || "nothing"}:{" "}
          {fmt(item.adjusted_correlation)} (p = {fmt(item.adjusted_p_value)})
        </p>
      )}
      <ConfidenceBox confidence={item.confidence} />
      <ListBox title="Notes" items={item.notes} />
    </li>
  );
}

function HypothesesView({ results, statement }: { results: Hypothesis[]; statement: string }) {
  return (
    <div className="space-y-3 text-sm">
      <p className="text-amber-300">{statement}</p>
      <ul className="space-y-3">
        {results.map((item) => (
          <HypothesisCard key={`${item.cause}-${item.effect}`} item={item} />
        ))}
      </ul>
    </div>
  );
}

function RulesConfView({ result }: { result: RulesConfResult }) {
  return (
    <div className="space-y-3 text-sm">
      <p className="text-slate-300">{result.statement}</p>
      <Bars values={result.given} barClass="bg-slate-500" />
      {result.derived.length > 0 && (
        <ul className="space-y-2">
          {result.derived.map((d) => (
            <li key={d.fact} className="rounded-lg bg-slate-900 px-3 py-2">
              <div className="flex justify-between">
                <span className="font-medium text-emerald-300">{d.fact}</span>
                <span>{pct(d.confidence)}</span>
              </div>
              <div className="mt-1 h-2 rounded bg-slate-800">
                <div className="h-2 rounded bg-emerald-500" style={{ width: pct(d.confidence) }} />
              </div>
              <p className="mt-1 text-xs text-slate-400">via {d.rules.join(", ")}</p>
            </li>
          ))}
        </ul>
      )}
      <ListBox title="Assumptions" items={result.assumptions} tone="warn" />
    </div>
  );
}

function ProbDecideView({ result }: { result: ProbDecideResult }) {
  return (
    <div className="space-y-3 text-sm">
      <p className={result.best_stable ? "text-emerald-300" : "text-amber-300"}>{result.statement}</p>
      <ul className="space-y-2">
        {result.ranking.map((o) => (
          <li key={o.name} className="rounded-lg bg-slate-900 px-3 py-2">
            <div className="flex justify-between">
              <span>{o.name}</span>
              <span className="font-medium">score {o.score}</span>
            </div>
            <div className="mt-1 h-2 rounded bg-slate-800">
              <div
                className="h-2 rounded bg-indigo-500"
                style={{ width: `${Math.min(o.score, 100)}%` }}
              />
            </div>
            <p className="mt-1 text-xs text-slate-400">
              Wins {pct(result.win_share[o.name] ?? 0)} of {result.draws} simulated outcomes |{" "}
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

function ResultView({ outcome }: { outcome: NeuroOutcome }) {
  switch (outcome.kind) {
    case "causal":
      return <CausalView result={outcome.result} graph={outcome.graph} />;
    case "compare":
      return <CompareView result={outcome.result} />;
    case "query":
      return <QueryView result={outcome.result} />;
    case "discover":
      return <DiscoverView result={outcome.result} />;
    case "hypotheses":
      return <HypothesesView results={outcome.result.results} statement={outcome.result.statement} />;
    case "generate":
      return (
        <div className="space-y-3">
          <p className="text-xs text-slate-400">
            Model {outcome.result.proposed} hypothesis suggest pannichu. Provider:{" "}
            {outcome.result.provider}, attempts {outcome.result.attempts}, {outcome.result.elapsed_ms} ms
          </p>
          <ListBox title="Dropped proposals" items={outcome.result.dropped} tone="warn" />
          <HypothesesView results={outcome.result.results} statement={outcome.result.statement} />
        </div>
      );
    case "belief":
      return <BeliefView result={outcome.result} />;
    case "utility":
      return <UtilityView result={outcome.result} />;
    case "interval":
      return <IntervalView result={outcome.result} />;
    case "rules_conf":
      return <RulesConfView result={outcome.result} />;
    case "prob_decide":
      return <ProbDecideView result={outcome.result} />;
  }
}

const CAUSAL_KINDS: NeuroOutcome["kind"][] = ["causal", "compare", "discover", "hypotheses", "generate"];

// ----------------------------------------------------------------- helpers

function edgesFromBody(body: unknown): GraphEdge[] {
  if (!body || typeof body !== "object") return [];
  const raw = (body as { edges?: unknown }).edges;
  if (!Array.isArray(raw)) return [];
  const edges: GraphEdge[] = [];
  for (const item of raw) {
    if (item && typeof item === "object") {
      const { cause, effect } = item as { cause?: unknown; effect?: unknown };
      if (typeof cause === "string" && typeof effect === "string") {
        edges.push({ a: cause, b: effect, directed: true });
      }
    }
  }
  return edges;
}

function solveToOutcome(solved: SolveResult): NeuroOutcome {
  switch (solved.kind) {
    case "causal":
      return {
        kind: "causal",
        result: solved.result as unknown as CausalResult,
        graph: edgesFromBody(solved.problem),
      };
    case "bayes":
      return { kind: "compare", result: solved.result as unknown as BayesCompareResult };
    case "belief":
      return { kind: "belief", result: solved.result as unknown as BeliefResult };
    case "utility":
      return { kind: "utility", result: solved.result as unknown as UtilityResult };
  }
}

// ------------------------------------------------------------------ the panel

interface Props {
  token: string;
  onAuthExpired: () => void;
}

export default function NeuroSymPanel({ token, onAuthExpired }: Props) {
  const [mode, setMode] = useState<NeuroMode>("ask");
  const [question, setQuestion] = useState(SAMPLE_QUESTION);
  const [texts, setTexts] = useState<Record<DirectMode, string>>(EXAMPLES);
  const [csvText, setCsvText] = useState("");
  const [csvError, setCsvError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [outcome, setOutcome] = useState<NeuroOutcome | null>(null);
  const [solved, setSolved] = useState<SolveResult | null>(null);
  const [status, setStatus] = useState<NeuroStatus | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetchNeuroStatus(token)
      .then((st) => {
        if (!cancelled) setStatus(st);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 401) {
          onAuthExpired();
          return;
        }
        setError(err instanceof Error ? err.message : "Neuro-symbolic info load aagala");
      });
    return () => {
      cancelled = true;
    };
  }, [token, onAuthExpired]);

  function switchMode(next: NeuroMode) {
    if (busy) return;
    setMode(next);
    setError(null);
    setOutcome(null);
    setSolved(null);
    setCsvError(null);
  }

  function onUseCsv() {
    if (mode === "ask") return;
    try {
      const columns = csvToColumns(csvText);
      setTexts({ ...texts, [mode]: mergeColumns(texts[mode], columns) });
      setCsvError(null);
    } catch (err) {
      setCsvError(err instanceof Error ? err.message : "CSV parse aagala");
    }
  }

  async function onRun() {
    setError(null);
    setOutcome(null);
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
        case "ask": {
          const answer = await solveNeuro(token, { question: question.trim() }, controller.signal);
          setSolved(answer);
          setOutcome(solveToOutcome(answer));
          break;
        }
        case "causal":
          setOutcome({ kind: "causal", result: await runCausal(token, body), graph: edgesFromBody(body) });
          break;
        case "compare":
          setOutcome({ kind: "compare", result: await runBayesCompare(token, body) });
          break;
        case "query":
          setOutcome({ kind: "query", result: await runBayesQuery(token, body) });
          break;
        case "discover":
          setOutcome({ kind: "discover", result: await runDiscover(token, body) });
          break;
        case "hypotheses":
          setOutcome({ kind: "hypotheses", result: await runHypotheses(token, body) });
          break;
        case "generate":
          setOutcome({ kind: "generate", result: await runGenerate(token, body, controller.signal) });
          break;
        case "belief":
          setOutcome({ kind: "belief", result: await runBelief(token, body) });
          break;
        case "utility":
          setOutcome({ kind: "utility", result: await runUtility(token, body) });
          break;
        case "interval": {
          const isRate = typeof body === "object" && body !== null && "trials" in body;
          setOutcome({
            kind: "interval",
            result: isRate ? await runRate(token, body) : await runBootstrap(token, body),
          });
          break;
        }
        case "rules_conf":
          setOutcome({ kind: "rules_conf", result: await runRulesConfidence(token, body) });
          break;
        case "prob_decide":
          setOutcome({ kind: "prob_decide", result: await runProbDecide(token, body) });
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

  const modelMode = mode === "ask" || mode === "generate";
  const canRun = mode === "ask" ? question.trim().length > 0 : texts[mode].trim().length > 0;
  const showCsv = mode !== "ask" && COLUMN_MODES.includes(mode);

  return (
    <section className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
      <div role="group" aria-label="Neuro-symbolic mode" className="flex flex-wrap gap-2">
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
        <div className="space-y-2">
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
          {showCsv && (
            <details className="rounded-lg border border-slate-700 p-2 text-xs text-slate-300">
              <summary className="cursor-pointer">CSV paste pannu (header row + numbers)</summary>
              <textarea
                value={csvText}
                onChange={(e) => setCsvText(e.target.value)}
                rows={6}
                spellCheck={false}
                aria-label="CSV data"
                placeholder={"heat,ice_cream,drowning\n1.2,0.9,1.4\n..."}
                className="mt-2 w-full resize-y rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs outline-none focus:border-indigo-500"
              />
              <button
                type="button"
                onClick={onUseCsv}
                disabled={busy || csvText.trim().length === 0}
                className="mt-1 rounded-lg border border-slate-600 px-3 py-1 hover:bg-slate-800 disabled:opacity-50"
              >
                Columns-ah JSON-la podu
              </button>
              {csvError && (
                <p role="alert" className="mt-1 text-red-300">
                  {csvError}
                </p>
              )}
            </details>
          )}
        </div>
      )}

      {error && (
        <p role="alert" className="rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300">
          {error}
        </p>
      )}

      <div className="flex items-center gap-3">
        {busy && modelMode ? (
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
          {busy && modelMode && "Model yosikkudhu... (first time load aagum, slow)"}
          {busy && !modelMode && "Solve aagudhu..."}
        </span>
      </div>

      {outcome && (
        <div className="space-y-3 rounded-lg border border-slate-700 p-3">
          {solved && (
            <p className="text-sm">
              <span className="font-medium text-indigo-300">{solved.kind}</span> problem-ah model
              structure pannirukku. {solved.summary}
            </p>
          )}
          <ResultView outcome={outcome} />
          {CAUSAL_KINDS.includes(outcome.kind) && (
            <p className="rounded-lg bg-amber-950 px-3 py-2 text-xs text-amber-200">
              {NOT_PROVEN_TEXT}
            </p>
          )}
          {solved && (
            <>
              <p className="text-xs text-amber-300">{solved.caveat}</p>
              <p className="text-xs text-slate-500">
                Provider: {solved.provider} | attempts: {solved.attempts} | {solved.elapsed_ms} ms
              </p>
              <details className="text-xs text-slate-400">
                <summary className="cursor-pointer">Model uruvaakkina problem (JSON)</summary>
                <pre className="mt-2 overflow-x-auto rounded bg-slate-900 p-2">
                  {JSON.stringify(solved.problem, null, 2)}
                </pre>
              </details>
            </>
          )}
        </div>
      )}

      {status && (
        <p className="text-xs text-slate-500">
          Limits: {status.limits.max_graph_nodes} graph nodes, {status.limits.max_bayes_nodes} Bayes
          nodes, {status.limits.max_discovery_variables} discovery columns,{" "}
          {status.limits.max_discovery_rows} rows. Engines pure Python + numpy, model illama work
          aagum (Ask, Generate mattum model use pannum).
        </p>
      )}
    </section>
  );
}