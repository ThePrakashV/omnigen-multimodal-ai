"use client";

import { useState, type FormEvent } from "react";
import { Section, button, field } from "@/components/knowledge/ui";
import type { ExportOption, RegisterBody } from "@/lib/modelRegistryApi";

interface Props {
  exports: ExportOption[];
  names: string[];
  busy: boolean;
  onRegister: (body: RegisterBody) => Promise<boolean>;
}

const label = (item: ExportOption) => {
  const metrics = Object.entries(item.metrics)
    .filter(([key]) => key === "accuracy" || key === "rmse")
    .map(([key, value]) => `${key} ${value.toFixed(3)}`)
    .join(", ");
  const when = new Date(item.created_at * 1000).toLocaleString();
  return [item.arch, item.dataset, metrics, when].filter(Boolean).join(" · ");
};

export default function RegisterForm({ exports, names, busy, onRegister }: Props) {
  const [jobId, setJobId] = useState("");
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [note, setNote] = useState("");

  // The chosen export may have been deleted meanwhile: then fall back to the newest one
  const chosen = exports.find((item) => item.job_id === jobId) ?? exports[0];
  const isNewName = !names.includes(name.trim());

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!chosen || !name.trim()) return;
    const body = { job_id: chosen.job_id, name: name.trim(), description, note };
    if (await onRegister(body)) setNote("");
  }

  return (
    <Section title="Register a model">
      {exports.length === 0 ? (
        <p className="text-sm text-slate-400">
          Export edhuvum illa. DL Studio-la oru model train panni &quot;Export&quot; pannunga,
          apram inga varum.
        </p>
      ) : (
        <form onSubmit={(e) => void submit(e)} className="flex flex-col gap-2">
          <select
            value={chosen?.job_id ?? ""}
            onChange={(e) => setJobId(e.target.value)}
            aria-label="DL Studio export"
            className={field}
          >
            {exports.map((item) => (
              <option key={item.job_id} value={item.job_id}>
                {label(item)}
              </option>
            ))}
          </select>
          <div className="flex flex-wrap gap-2">
            <input
              value={name}
              onChange={(e) => setName(e.target.value)}
              list="model-names"
              maxLength={100}
              placeholder="Model name"
              aria-label="Model name"
              className={`${field} min-w-0 flex-1`}
            />
            <datalist id="model-names">
              {names.map((item) => (
                <option key={item} value={item} />
              ))}
            </datalist>
            {isNewName && (
              <input
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                maxLength={300}
                placeholder="Description (optional)"
                aria-label="Model description"
                className={`${field} min-w-0 flex-1`}
              />
            )}
            <input
              value={note}
              onChange={(e) => setNote(e.target.value)}
              maxLength={300}
              placeholder="Version note (optional)"
              aria-label="Version note"
              className={`${field} min-w-0 flex-1`}
            />
            <button type="submit" className={button} disabled={busy || !name.trim()}>
              {isNewName ? "Register" : "Add version"}
            </button>
          </div>
        </form>
      )}
    </Section>
  );
}