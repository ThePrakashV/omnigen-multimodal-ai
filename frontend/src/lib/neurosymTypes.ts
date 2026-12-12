// Types for the Phase 21 neuro-symbolic API (/api/v1/neurosym/*).
// Evidence levels: there is no "proven" level on purpose.

export type EvidenceLevel =
  | "association_only"
  | "causal_hypothesis"
  | "adjusted_observational"
  | "experimental";

export interface Confidence {
  score: number;
  label: string;
  evidence_level: EvidenceLevel;
  cap: number;
  statement: string;
  caveats: string[];
}

export interface GraphEdge {
  a: string;
  b: string;
  directed: boolean;
}

// ----------------------------------------------------------- causal and bayes
export interface CausalResult {
  treatment: string;
  outcome: string;
  effect_possible: boolean;
  adjustment_set: string[];
  valid: boolean;
  confounders: string[];
  mediators: string[];
  assumptions: string[];
  notes: string[];
  independence: { x: string; y: string; given: string[]; separated: boolean }[];
  confidence: Confidence;
  statement: string;
}

export interface BayesQueryResult {
  target: string;
  distribution: Record<string, number>;
  evidence: Record<string, string>;
  do: Record<string, string>;
  statement: string;
}

export interface BayesCompareResult {
  target: string;
  treatment: string;
  state: string;
  observe: Record<string, number>;
  do: Record<string, number>;
  gap: number;
  differs: boolean;
  statement: string;
}

// ------------------------------------------------- uncertainty and evidence
export interface IntervalResult {
  kind: "bootstrap_mean" | "bootstrap_median" | "rate";
  estimate: number;
  low: number;
  high: number;
  width: number;
  level: number;
  n: number;
  statement: string;
}

export interface BeliefResult {
  prior: number;
  posterior: number;
  steps: { evidence: string; likelihood_ratio: number; probability_after: number }[];
  assumptions: string[];
  statement: string;
}

export interface UtilityResult {
  ranking: { name: string; expected_utility: number }[];
  best: string;
  margin: number | null;
  tie: boolean;
  statement: string;
}

// ------------------------------------------------------ discovery, hypotheses
export interface DiscoveredEdge {
  a: string;
  b: string;
  directed: boolean;
  correlation: number;
  evidence_level: EvidenceLevel;
  note: string;
}

export interface DiscoverResult {
  variables: string[];
  edges: DiscoveredEdge[];
  n_rows: number;
  alpha: number;
  tests_run: number;
  limit_reached: boolean;
  conflicts: number;
  assumptions: string[];
  warnings: string[];
  confidence: Confidence;
  statement: string;
}

export type Verdict = "untested" | "association_found" | "no_association" | "contradicts_graph";

export interface Hypothesis {
  cause: string;
  effect: string;
  mechanism: string;
  verdict: Verdict;
  correlation: number | null;
  ci_low: number | null;
  ci_high: number | null;
  p_value: number | null;
  adjustment_set: string[];
  adjusted_correlation: number | null;
  adjusted_p_value: number | null;
  evidence_level: EvidenceLevel;
  confidence: Confidence;
  notes: string[];
}

export interface HypothesesResult {
  results: Hypothesis[];
  statement: string;
}

export interface GenerateResult {
  proposed: number;
  dropped: string[];
  results: Hypothesis[];
  statement: string;
  provider: string;
  attempts: number;
  elapsed_ms: number;
}

// ---------------------------------------------------------- Phase 20 bridge
export interface RulesConfResult {
  given: Record<string, number>;
  derived: { fact: string; confidence: number; rules: string[] }[];
  assumptions: string[];
  statement: string;
}

export interface ProbDecideResult {
  ranking: { name: string; score: number; breakdown: Record<string, number> }[];
  best: string;
  margin: number | null;
  tie: boolean;
  win_share: Record<string, number>;
  best_stable: boolean;
  draws: number;
  statement: string;
}

// -------------------------------------------------------------------- solve
export interface SolveBody {
  question: string;
}

export interface SolveResult {
  kind: "causal" | "bayes" | "belief" | "utility";
  problem: Record<string, unknown>;
  result: Record<string, unknown>;
  summary: string;
  caveat: string;
  provider: string;
  attempts: number;
  elapsed_ms: number;
}

export interface NeuroStatus {
  engines: string[];
  solver_kinds: string[];
  evidence_levels: string[];
  limits: Record<string, number>;
}

// ----------------------------------------------------------------- UI modes
export type DirectMode =
  | "causal"
  | "compare"
  | "query"
  | "discover"
  | "hypotheses"
  | "generate"
  | "belief"
  | "utility"
  | "interval"
  | "rules_conf"
  | "prob_decide";

export type NeuroMode = "ask" | DirectMode;

export type NeuroOutcome =
  | { kind: "causal"; result: CausalResult; graph: GraphEdge[] }
  | { kind: "compare"; result: BayesCompareResult }
  | { kind: "query"; result: BayesQueryResult }
  | { kind: "discover"; result: DiscoverResult }
  | { kind: "hypotheses"; result: HypothesesResult }
  | { kind: "generate"; result: GenerateResult }
  | { kind: "belief"; result: BeliefResult }
  | { kind: "utility"; result: UtilityResult }
  | { kind: "interval"; result: IntervalResult }
  | { kind: "rules_conf"; result: RulesConfResult }
  | { kind: "prob_decide"; result: ProbDecideResult };