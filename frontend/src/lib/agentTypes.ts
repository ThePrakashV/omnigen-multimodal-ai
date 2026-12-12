// Phase 12: single agent and multi-agent team (backend: /agents and /team)

export interface AgentToolInfo {
  name: string;
  description: string;
}

export interface AgentStatusInfo {
  tools: AgentToolInfo[];
  default_max_steps: number;
  max_steps_limit: number;
  timeout_seconds: number;
}

export interface AgentStepInfo {
  step: number;
  tool: string;
  input: string;
  output: string;
}

export type AgentStopReason = "final" | "max_steps" | "fallback";

export interface AgentRunBody {
  question: string;
  provider?: string;
  model?: string;
  max_steps?: number;
  tools?: string[];
}

export interface AgentRunResult {
  run_id: string;
  provider: string;
  answer: string;
  stopped: AgentStopReason;
  steps: AgentStepInfo[];
  elapsed_ms: number;
}

export interface TeamStatusInfo {
  agents: AgentToolInfo[];
  tools: AgentToolInfo[];
  default_max_rounds: number;
  max_rounds_limit: number;
  default_researcher_steps: number;
  researcher_steps_limit: number;
  timeout_seconds: number;
}

export type TeamStopReason = "final" | "max_rounds" | "fallback";

export interface TeamRunBody {
  question: string;
  provider?: string;
  model?: string;
  max_rounds?: number;
  researcher_steps?: number;
}

export type TeamMember = "supervisor" | "researcher" | "writer";

export interface TeamTraceItem {
  round: number;
  agent: TeamMember;
  detail: string;
}

export interface TeamRunResult {
  run_id: string;
  provider: string;
  answer: string;
  stopped: TeamStopReason;
  trace: TeamTraceItem[];
  steps: AgentStepInfo[];
  elapsed_ms: number;
}

// Live frame pushed over the WebSocket while an agent or a team is working.
// Single agent frames have no "agent" field; team frames have one.
export type AgentFrameState =
  | "started"
  | "thinking"
  | "tool_call"
  | "observation"
  | "done"
  | "error";

export interface AgentFrame {
  type: "agent_status";
  run_id: string;
  agent?: "team" | TeamMember;
  state: AgentFrameState;
  step: number;
  message: string;
}