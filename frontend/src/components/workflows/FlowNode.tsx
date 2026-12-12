"use client";

import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";
import type { ConfigValue, NodeType } from "@/lib/workflowApi";

export type FlowData = {
  kind: NodeType;
  label: string;
  config: Record<string, ConfigValue>;
  // Filled in while showing problems or a run
  state?: string;
};

export type FlowNodeType = Node<FlowData, "step">;

export const KIND_NAMES: Record<NodeType, string> = {
  input: "Input",
  output: "Output",
  template: "Text template",
  condition: "Condition",
  llm: "LLM",
  agent: "Agent",
  tool: "Tool / Plugin",
};

const BORDERS: Record<string, string> = {
  running: "border-amber-400",
  done: "border-emerald-500",
  error: "border-red-500",
  skipped: "border-slate-700 opacity-50",
};

function summary(data: FlowData): string {
  const c = data.config;
  if (data.kind === "input" || data.kind === "output") return String(c.name ?? "");
  if (data.kind === "tool") return String(c.tool ?? "tool select pannunga");
  if (data.kind === "condition") return `${c.operator ?? ""} ${c.value ?? ""}`;
  return String(c.prompt ?? c.template ?? "");
}

export default function FlowNode({ id, data, selected }: NodeProps<FlowNodeType>) {
  const border = BORDERS[data.state ?? ""] ?? (selected ? "border-indigo-400" : "border-slate-600");
  return (
    <div className={`w-48 rounded-lg border-2 bg-slate-900 px-3 py-2 text-slate-100 ${border}`}>
      {data.kind !== "input" && <Handle type="target" position={Position.Left} />}
      <div className="text-xs font-semibold">{data.label || KIND_NAMES[data.kind]}</div>
      <div className="truncate text-[11px] text-slate-400">{summary(data)}</div>
      <div className="text-[10px] text-slate-500">
        {id}
        {data.state ? ` · ${data.state}` : ""}
      </div>
      {data.kind === "condition" ? (
        <>
          <span className="absolute -right-8 top-1 text-[10px] text-emerald-400">true</span>
          <Handle type="source" position={Position.Right} id="true" style={{ top: "30%" }} />
          <span className="absolute -right-8 bottom-1 text-[10px] text-red-400">false</span>
          <Handle type="source" position={Position.Right} id="false" style={{ top: "70%" }} />
        </>
      ) : (
        data.kind !== "output" && <Handle type="source" position={Position.Right} id="out" />
      )}
    </div>
  );
}