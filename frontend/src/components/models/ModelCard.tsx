"use client";

import { useState } from "react";
import { Section, button, field } from "@/components/knowledge/ui";
import {
  STAGES,
  type FileKind,
  type ModelVersion,
  type RegisteredModel,
  type Stage,
} from "@/lib/modelRegistryApi";

interface Props {
  model: RegisteredModel;
  busy: boolean;
  onStage: (version: number, stage: Stage) => void;
  onVerify: (version: number) => void;
  onDownload: (version: number, kind: FileKind) => void;
  onDeleteVersion: (version: number) => void;
  onDeleteModel: () => void;
}

const LOWER_IS_BETTER = new Set(["rmse", "mae", "train_rmse", "baseline_rmse"]);
const HIDDEN = new Set(["train_accuracy", "baseline_accuracy", "train_rmse", "train_r2", "baseline_rmse"]);

// The best value of each metric among the versions (only when there is something to compare)
function bestValues(versions: ModelVersion[], keys: string[]) {
  const best: Record<string, number> = {};
  for (const key of keys) {
    const values = versions.flatMap((v) => (key in v.metrics ? [v.metrics[key]] : []));
    if (values.length > 1) {
      best[key] = LOWER_IS_BETTER.has(key) ? Math.min(...values) : Math.max(...values);
    }
  }
  return best;
}

export default function ModelCard(props: Props) {
  const { model, busy } = props;
  // "model" or a version number that waits for a second click
  const [confirm, setConfirm] = useState<number | "model" | null>(null);
  const keys = [...new Set(model.versions.flatMap((v) => Object.keys(v.metrics)))].filter(
    (key) => !HIDDEN.has(key),
  );
  const best = bestValues(model.versions, keys);
  const hasProduction = model.versions.some((v) => v.stage === "production");

  return (
    <Section title={model.name}>
      {model.description && <p className="mb-2 text-xs text-slate-400">{model.description}</p>}
      {model.versions.length === 0 ? (
        <p className="text-sm text-slate-400">Versions illa.</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="text-slate-400">
              <tr>
                {["Version", "Stage", "Network", "Data", ...keys, "ONNX check", "Files", ""].map(
                  (head, index) => (
                    <th key={index} className="py-1 pr-3 font-medium">
                      {head}
                    </th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {model.versions.map((v) => (
                <tr key={v.version} className="border-t border-slate-800 align-top">
                  <td className="py-2 pr-3">
                    <span className="font-semibold">v{v.version}</span>
                    {v.note && <p className="max-w-40 break-words text-slate-500">{v.note}</p>}
                  </td>
                  <td className="py-2 pr-3">
                    <select
                      value={v.stage}
                      disabled={busy}
                      onChange={(e) => props.onStage(v.version, e.target.value as Stage)}
                      aria-label={`Stage of ${model.name} v${v.version}`}
                      className={`${field} text-xs ${
                        v.stage === "production" ? "border-emerald-600 text-emerald-300" : ""
                      }`}
                    >
                      {STAGES.map((stage) => (
                        <option key={stage} value={stage}>
                          {stage}
                        </option>
                      ))}
                    </select>
                  </td>
                  <td className="py-2 pr-3">{v.arch}</td>
                  <td className="py-2 pr-3">{v.dataset}</td>
                  {keys.map((key) => (
                    <td
                      key={key}
                      className={`py-2 pr-3 ${
                        v.metrics[key] === best[key] ? "font-semibold text-emerald-300" : ""
                      }`}
                    >
                      {key in v.metrics ? v.metrics[key].toFixed(4) : "-"}
                    </td>
                  ))}
                  <td className="py-2 pr-3">
                    {v.onnx_passed ? (
                      <span className="text-emerald-300">passed</span>
                    ) : (
                      <span className="text-amber-300">not passed</span>
                    )}
                  </td>
                  <td className="py-2 pr-3">
                    <div className="flex flex-wrap gap-1">
                      {(["onnx", "weights", "meta"] as const).map(
                        (kind) =>
                          v.files[kind] !== null && (
                            <button
                              key={kind}
                              className={button}
                              onClick={() => props.onDownload(v.version, kind)}
                              aria-label={`Download ${kind} of ${model.name} v${v.version}`}
                            >
                              {kind}
                            </button>
                          ),
                      )}
                    </div>
                  </td>
                  <td className="py-2">
                    <div className="flex flex-wrap gap-1">
                      <button
                        className={button}
                        disabled={busy}
                        onClick={() => props.onVerify(v.version)}
                      >
                        Verify
                      </button>
                      <button
                        className={button}
                        disabled={busy || v.stage === "production"}
                        onClick={() => {
                          if (confirm !== v.version) return setConfirm(v.version);
                          setConfirm(null);
                          props.onDeleteVersion(v.version);
                        }}
                      >
                        {confirm === v.version ? "Confirm" : "Delete"}
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <button
        className={`${button} mt-3`}
        disabled={busy || hasProduction}
        title={hasProduction ? "Production version irukku: mudhalla stage maathunga" : undefined}
        onClick={() => {
          if (confirm !== "model") return setConfirm("model");
          setConfirm(null);
          props.onDeleteModel();
        }}
      >
        {confirm === "model" ? "Confirm delete model" : "Delete model"}
      </button>
    </Section>
  );
}