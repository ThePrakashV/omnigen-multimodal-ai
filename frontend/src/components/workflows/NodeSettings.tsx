"use client";

import { button, field } from "@/components/knowledge/ui";
import { KIND_NAMES, type FlowNodeType } from "@/components/workflows/FlowNode";
import type { Catalog, ConfigValue } from "@/lib/workflowApi";

interface Props {
  node: FlowNodeType;
  catalog: Catalog | null;
  onLabel: (label: string) => void;
  onConfig: (key: string, value: ConfigValue | null) => void;
  onDelete: () => void;
}

const HINT = "{{input}} = ulla varra text, {{node_id}} = munnaadi irukkira node output";

export default function NodeSettings({ node, catalog, onLabel, onConfig, onDelete }: Props) {
  const { kind, config, label } = node.data;
  const value = (key: string) => String(config[key] ?? "");

  const text = (key: string, title: string, rows = 0) => (
    <label className="flex flex-col gap-1 text-xs text-slate-300">
      {title}
      {rows ? (
        <textarea
          rows={rows}
          maxLength={4000}
          value={value(key)}
          onChange={(e) => onConfig(key, e.target.value || null)}
          className={field}
        />
      ) : (
        <input
          maxLength={4000}
          value={value(key)}
          onChange={(e) => onConfig(key, e.target.value || null)}
          className={field}
        />
      )}
    </label>
  );

  const select = (key: string, title: string, options: string[]) => (
    <label className="flex flex-col gap-1 text-xs text-slate-300">
      {title}
      <select value={value(key)} onChange={(e) => onConfig(key, e.target.value || null)} className={field}>
        <option value="">-- select --</option>
        {options.map((o) => (
          <option key={o} value={o}>
            {o}
          </option>
        ))}
      </select>
    </label>
  );

  const tool = catalog?.tools.find((t) => t.name === value("tool"));

  return (
    <div className="flex flex-col gap-2">
      <p className="text-sm font-semibold">
        {KIND_NAMES[kind]} <span className="text-xs text-slate-500">({node.id})</span>
      </p>
      <label className="flex flex-col gap-1 text-xs text-slate-300">
        Label
        <input maxLength={60} value={label} onChange={(e) => onLabel(e.target.value)} className={field} />
      </label>

      {(kind === "input" || kind === "output") && text("name", "Name")}
      {kind === "input" && text("default", "Default value", 2)}
      {kind === "template" && text("template", "Template", 5)}
      {kind === "condition" && (
        <>
          {select("operator", "Operator", catalog?.operators ?? [])}
          {value("operator") !== "is_empty" && text("value", "Value")}
        </>
      )}
      {kind === "llm" && (
        <>
          {text("prompt", "Prompt", 5)}
          {text("system", "System instruction (optional)", 2)}
          {text("model", "Model (optional, empty = default)")}
        </>
      )}
      {kind === "agent" && (
        <>
          {text("prompt", "Task for the agent", 5)}
          <label className="flex flex-col gap-1 text-xs text-slate-300">
            Max steps (1-8)
            <input
              type="number"
              min={1}
              max={8}
              value={value("max_steps")}
              onChange={(e) => onConfig("max_steps", e.target.value ? Number(e.target.value) : null)}
              className={field}
            />
          </label>
        </>
      )}
      {kind === "tool" && (
        <>
          {select("tool", "Tool", catalog?.tools.map((t) => t.name) ?? [])}
          {tool && <p className="text-[11px] text-slate-400">{tool.description}</p>}
          {text("input", "Tool input (empty = {{input}})", 3)}
        </>
      )}

      {kind !== "input" && kind !== "output" && <p className="text-[11px] text-slate-500">{HINT}</p>}
      <button type="button" className={button} onClick={onDelete}>
        Delete node
      </button>
    </div>
  );
}