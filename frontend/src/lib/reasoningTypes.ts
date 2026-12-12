// Shapes of the /api/v1/reasoning answers (Phase 20B).
export type ReasoningMode = "ask" | "rules" | "plan" | "schedule" | "decide";
export type DirectMode = Exclude<ReasoningMode, "ask">;

export interface ReasoningStatusInfo {
  engines: string[];
  solver_kinds: string[];
  limits: Record<string, number>;
}

export interface RuleStep {
  rule: string;
  derived: string;
  because: string[];
}

export interface RulesResult {
  facts: string[];
  derived: string[];
  steps: RuleStep[];
  rounds: number;
  explanations: Record<string, RuleStep[]>;
  not_found: string[];
}

export interface PlanResult {
  found: boolean;
  reason: "goal_already_met" | "found" | "no_plan" | "limit_reached";
  steps: string[];
  nodes_explored: number;
}

export interface ScheduleItem {
  name: string;
  start: number;
  end: number;
}

export interface ScheduleResult {
  items: ScheduleItem[];
  total: number;
  critical_path: string[];
  meets_deadline: boolean | null;
}

export interface OptionScore {
  name: string;
  score: number;
  breakdown: Record<string, number>;
}

export interface DecideResult {
  ranking: OptionScore[];
  best: string;
  margin: number | null;
  tie: boolean;
}

export type ReasoningOutcome =
  | { kind: "rules"; result: RulesResult }
  | { kind: "plan"; result: PlanResult }
  | { kind: "schedule"; result: ScheduleResult }
  | { kind: "decide"; result: DecideResult };

interface SolveBase {
  problem: Record<string, unknown>;
  summary: string;
  provider: string;
  attempts: number;
  elapsed_ms: number;
}

export type SolveResponse = SolveBase & ReasoningOutcome;

export interface SolveBody {
  question: string;
  provider?: string;
  model?: string;
}