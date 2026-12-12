"use client";

import type {
  DatasetMeta,
  MlStatus,
  MlTask,
  ParamSpec,
  PreprocessSettings,
  PreviewResult,
  TrainingSettings,
} from "@/lib/mlLabTypes";
import { BarList } from "./Charts";
import { paramDefaults } from "./defaults";

interface Props {
  status: MlStatus;
  dataset: DatasetMeta;
  preprocess: PreprocessSettings;
  training: TrainingSettings;
  onPreprocess: (next: PreprocessSettings) => void;
  onTraining: (next: TrainingSettings) => void;
  onTask: (task: MlTask) => void;
  preview: PreviewResult | null;
  previewing: boolean;
  busy: boolean;
  onPreview: () => void;
  onTrain: () => void;
}

const inputClass =
  "w-full rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-sm text-slate-100";

function Field({ label, children, hint }: { label: string; children: React.ReactNode; hint?: string }) {
  return (
    <label className="flex flex-col gap-1 text-xs text-slate-400">
      {label}
      {children}
      {hint ? <span className="text-slate-500">{hint}</span> : null}
    </label>
  );
}

function SelectBox({
  value,
  options,
  onChange,
  label,
}: {
  value: string;
  options: string[];
  onChange: (value: string) => void;
  label: string;
}) {
  return (
    <Field label={label}>
      <select value={value} onChange={(e) => onChange(e.target.value)} className={inputClass}>
        {options.map((option) => (
          <option key={option} value={option}>
            {option}
          </option>
        ))}
      </select>
    </Field>
  );
}

function ParamInput({
  name,
  spec,
  value,
  onChange,
}: {
  name: string;
  spec: ParamSpec;
  value: number | string;
  onChange: (value: number | string) => void;
}) {
  if (spec.type === "choice") {
    return (
      <SelectBox label={name} value={String(value)} options={spec.choices} onChange={onChange} />
    );
  }
  return (
    <Field label={name} hint={`${spec.min} to ${spec.max}`}>
      <input
        type="number"
        min={spec.min}
        max={spec.max}
        step={spec.type === "int" ? 1 : "any"}
        value={value}
        onChange={(e) => {
          const next = e.target.valueAsNumber;
          if (Number.isFinite(next)) {
            onChange(next);
          }
        }}
        className={inputClass}
      />
    </Field>
  );
}

export default function SettingsPanel({
  status,
  dataset,
  preprocess,
  training,
  onPreprocess,
  onTraining,
  onTask,
  preview,
  previewing,
  busy,
  onPreview,
  onTrain,
}: Props) {
  const task = preprocess.task;
  const columns = dataset.profile.column_info;
  const supervised = task !== "clustering";
  const targetOptions = task === "regression" ? columns.filter((c) => c.kind === "numeric") : columns;
  const featureCandidates = columns.filter((c) => c.name !== preprocess.target);
  const allFeatures = preprocess.features === undefined;
  const algorithms = status.algorithms[task];
  const specs = algorithms[training.algorithm] ?? {};
  const ready = !supervised || Boolean(preprocess.target);

  function patch(change: Partial<PreprocessSettings>) {
    onPreprocess({ ...preprocess, ...change });
  }

  function toggleFeature(name: string, on: boolean) {
    const current = preprocess.features ?? featureCandidates.map((c) => c.name);
    const next = on ? [...current, name] : current.filter((n) => n !== name);
    patch({ features: next });
  }

  return (
    <section aria-label="Settings" className="flex flex-col gap-3 rounded-lg border border-slate-700 p-3">
      <h2 className="text-sm font-semibold">2. Task and settings</h2>

      <div className="grid gap-3 sm:grid-cols-2">
        <SelectBox
          label="Task"
          value={task}
          options={status.preprocessing.tasks}
          onChange={(value) => onTask(value as MlTask)}
        />
        {supervised ? (
          <Field label="Target column (what to predict)">
            <select
              value={preprocess.target ?? ""}
              onChange={(e) => patch({ target: e.target.value || undefined, features: undefined })}
              className={inputClass}
            >
              <option value="">- choose -</option>
              {targetOptions.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name}
                </option>
              ))}
            </select>
          </Field>
        ) : null}
      </div>

      <fieldset className="flex flex-col gap-1 text-xs text-slate-400">
        <legend className="mb-1">Feature columns</legend>
        <label className="flex items-center gap-2">
          <input
            type="checkbox"
            checked={allFeatures}
            onChange={(e) =>
              patch({ features: e.target.checked ? undefined : featureCandidates.map((c) => c.name) })
            }
          />
          All other columns
        </label>
        {!allFeatures ? (
          <div className="flex flex-wrap gap-x-4 gap-y-1">
            {featureCandidates.map((c) => (
              <label key={c.name} className="flex items-center gap-1">
                <input
                  type="checkbox"
                  checked={preprocess.features?.includes(c.name) ?? false}
                  onChange={(e) => toggleFeature(c.name, e.target.checked)}
                />
                {c.name}
              </label>
            ))}
          </div>
        ) : null}
      </fieldset>

      <div className="grid gap-3 sm:grid-cols-3">
        <SelectBox
          label="Missing numbers"
          value={preprocess.numeric_missing}
          options={status.preprocessing.numeric_missing}
          onChange={(value) => patch({ numeric_missing: value })}
        />
        <SelectBox
          label="Missing categories"
          value={preprocess.categorical_missing}
          options={status.preprocessing.categorical_missing}
          onChange={(value) => patch({ categorical_missing: value })}
        />
        <SelectBox
          label="Scaling"
          value={preprocess.scaling}
          options={status.preprocessing.scaling}
          onChange={(value) => patch({ scaling: value })}
        />
        <SelectBox
          label="Feature selection"
          value={preprocess.selection}
          options={
            supervised
              ? status.preprocessing.selection
              : status.preprocessing.selection.filter((s) => s !== "k_best")
          }
          onChange={(value) => patch({ selection: value })}
        />
        {preprocess.selection === "k_best" ? (
          <Field label="k (features to keep)" hint="at most the number of feature columns">
            <input
              type="number"
              min={1}
              max={50}
              step={1}
              value={preprocess.k}
              onChange={(e) => {
                const next = e.target.valueAsNumber;
                if (Number.isFinite(next)) {
                  patch({ k: next });
                }
              }}
              className={inputClass}
            />
          </Field>
        ) : null}
        {preprocess.selection === "variance" ? (
          <Field label="Variance threshold" hint="0 to 1000">
            <input
              type="number"
              min={0}
              max={1000}
              step="any"
              value={preprocess.variance_threshold}
              onChange={(e) => {
                const next = e.target.valueAsNumber;
                if (Number.isFinite(next)) {
                  patch({ variance_threshold: next });
                }
              }}
              className={inputClass}
            />
          </Field>
        ) : null}
      </div>

      <label className="flex items-center gap-2 text-xs text-slate-400">
        <input
          type="checkbox"
          checked={preprocess.drop_id_like}
          onChange={(e) => patch({ drop_id_like: e.target.checked })}
        />
        Drop ID-like text columns (almost every value different)
      </label>

      <div className="grid gap-3 border-t border-slate-800 pt-3 sm:grid-cols-3">
        <SelectBox
          label="Algorithm"
          value={training.algorithm}
          options={Object.keys(algorithms)}
          onChange={(value) =>
            onTraining({ ...training, algorithm: value, params: paramDefaults(status, task, value) })
          }
        />
        {Object.entries(specs).map(([name, spec]) => (
          <ParamInput
            key={`${training.algorithm}-${name}`}
            name={name}
            spec={spec}
            value={training.params[name] ?? spec.default}
            onChange={(value) =>
              onTraining({ ...training, params: { ...training.params, [name]: value } })
            }
          />
        ))}
        {supervised ? (
          <Field label="Test share" hint="0.1 to 0.5 (rows kept for the exam)">
            <input
              type="number"
              min={0.1}
              max={0.5}
              step={0.05}
              value={training.test_size ?? 0.2}
              onChange={(e) => {
                const next = e.target.valueAsNumber;
                if (Number.isFinite(next)) {
                  onTraining({ ...training, test_size: next });
                }
              }}
              className={inputClass}
            />
          </Field>
        ) : null}
        <Field label="Random seed" hint="same seed = same split and result">
          <input
            type="number"
            min={0}
            max={1000000}
            step={1}
            value={training.random_state}
            onChange={(e) => {
              const next = e.target.valueAsNumber;
              if (Number.isInteger(next)) {
                onTraining({ ...training, random_state: next });
              }
            }}
            className={inputClass}
          />
        </Field>
      </div>

      <div className="flex flex-wrap gap-2">
        <button
          onClick={onPreview}
          disabled={previewing || !ready}
          className="rounded-lg border border-slate-700 px-3 py-1 text-sm hover:bg-slate-800 disabled:opacity-50"
        >
          {previewing ? "Checking..." : "Preview preprocessing"}
        </button>
        <button
          onClick={onTrain}
          disabled={busy || !ready}
          className="rounded-lg border border-indigo-500 bg-indigo-950 px-3 py-1 text-sm text-indigo-200 hover:bg-indigo-900 disabled:opacity-50"
        >
          Train model
        </button>
      </div>
      {!ready ? <p className="text-xs text-amber-300">Choose a target column first.</p> : null}

      {preview ? (
        <div className="flex flex-col gap-2 rounded-lg border border-slate-800 bg-slate-900 p-3 text-xs text-slate-300">
          <div className="font-semibold">
            Preview only (fitted on all rows; real training fits on the training rows only)
          </div>
          <div>
            {preview.rows_used} of {preview.rows_in} rows used, {preview.numeric_features.length} numeric and{" "}
            {preview.categorical_features.length} text feature columns, {preview.features_after_encoding}{" "}
            features after encoding, {preview.features_kept} kept.
          </div>
          {preview.notes.length > 0 ? (
            <ul className="flex flex-col gap-1 text-amber-200">
              {preview.notes.map((note) => (
                <li key={note}>{note}</li>
              ))}
            </ul>
          ) : null}
          {preview.scores ? (
            <BarList
              items={preview.scores.map((s) => ({ label: s.feature, value: s.score }))}
            />
          ) : null}
        </div>
      ) : null}
    </section>
  );
}