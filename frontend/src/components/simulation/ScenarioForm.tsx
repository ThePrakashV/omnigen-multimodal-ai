"use client";

import type { Kind } from "@/lib/simulationApi";

// Phase 35D: the settings of each scenario

const FIELD = "w-full rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-sm";

export interface Setting {
  key: string;
  label: string;
  value: string;
  options?: string[];
}

export const SETTINGS: Record<Kind, Setting[]> = {
  gridworld: [
    { key: "size", label: "Grid size (3-20)", value: "6" },
    { key: "wall_fraction", label: "Walls (0-0.3)", value: "0.15" },
    { key: "slip", label: "Slip chance (0-0.5)", value: "0" },
    { key: "episodes", label: "Episodes", value: "500" },
    { key: "alpha", label: "Learning rate", value: "0.5" },
    { key: "gamma", label: "Discount", value: "0.95" },
    { key: "epsilon", label: "Exploration", value: "0.3" },
  ],
  bandit: [
    { key: "arms", label: "Win chance of each arm", value: "0.2, 0.5, 0.7" },
    {
      key: "strategy",
      label: "Strategy",
      value: "epsilon_greedy",
      options: ["epsilon_greedy", "ucb1", "thompson", "random"],
    },
    { key: "epsilon", label: "Exploration", value: "0.1" },
    { key: "pulls", label: "Pulls", value: "2000" },
  ],
  queue: [
    { key: "arrival_rate", label: "Arrivals per second", value: "4" },
    { key: "service_rate", label: "Served per second per server", value: "1.5" },
    { key: "servers", label: "Servers", value: "3" },
    { key: "capacity", label: "Waiting places", value: "100" },
    { key: "duration", label: "Simulated seconds", value: "1000" },
  ],
  agent: [
    {
      key: "questions",
      label: "One per line: question | expected text | tool (optional)",
      value: "What is 25 * 18? | 450 | calculator",
    },
  ],
};

export function defaults(kind: Kind): Record<string, string> {
  return Object.fromEntries(SETTINGS[kind].map((s) => [s.key, s.value]));
}

// Text of the form -> the scenario the backend expects. It does the real checking.
export function toScenario(kind: Kind, values: Record<string, string>) {
  if (kind === "agent") {
    const questions = values.questions
      .split("\n")
      .filter((line) => line.trim())
      .map((line) => {
        const [question = "", expected = "", tool = ""] = line.split("|").map((p) => p.trim());
        return { question, expected, expect_tool: tool };
      });
    return { kind, questions };
  }
  const entries = SETTINGS[kind].map((s) => {
    const text = values[s.key].trim();
    if (s.key === "arms") return [s.key, text.split(",").map((p) => Number(p.trim()))];
    if (s.options) return [s.key, text];
    return [s.key, text === "" ? null : Number(text)];
  });
  return { kind, ...Object.fromEntries(entries) };
}

export default function ScenarioForm({
  kind,
  values,
  onChange,
}: {
  kind: Kind;
  values: Record<string, string>;
  onChange: (values: Record<string, string>) => void;
}) {
  return (
    <div className="grid grid-cols-2 gap-2">
      {SETTINGS[kind].map((setting) => (
        <label
          key={setting.key}
          className={`flex flex-col gap-1 text-xs text-slate-400 ${
            setting.key === "questions" || setting.key === "arms" ? "col-span-2" : ""
          }`}
        >
          {setting.label}
          {setting.options ? (
            <select
              className={FIELD}
              value={values[setting.key]}
              onChange={(e) => onChange({ ...values, [setting.key]: e.target.value })}
            >
              {setting.options.map((o) => (
                <option key={o} value={o}>{o}</option>
              ))}
            </select>
          ) : setting.key === "questions" ? (
            <textarea
              className={`${FIELD} min-h-24`}
              value={values[setting.key]}
              onChange={(e) => onChange({ ...values, [setting.key]: e.target.value })}
            />
          ) : (
            <input
              className={FIELD}
              value={values[setting.key]}
              onChange={(e) => onChange({ ...values, [setting.key]: e.target.value })}
            />
          )}
        </label>
      ))}
    </div>
  );
}