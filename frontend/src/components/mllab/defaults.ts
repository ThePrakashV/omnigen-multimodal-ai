import type {
  ColumnInfo,
  MlStatus,
  MlTask,
  PreprocessSettings,
  TrainingSettings,
} from "@/lib/mlLabTypes";

export function paramDefaults(
  status: MlStatus,
  task: MlTask,
  algorithm: string,
): Record<string, number | string> {
  const specs = status.algorithms[task][algorithm] ?? {};
  const result: Record<string, number | string> = {};
  for (const [name, spec] of Object.entries(specs)) {
    result[name] = spec.default;
  }
  return result;
}

export function defaultTraining(status: MlStatus, task: MlTask): TrainingSettings {
  const algorithm = Object.keys(status.algorithms[task])[0];
  return {
    algorithm,
    params: paramDefaults(status, task, algorithm),
    test_size: task === "clustering" ? undefined : 0.2,
    random_state: 42,
  };
}

// The last column is the usual target. For regression it must be numeric.
export function pickTarget(task: MlTask, columns: ColumnInfo[]): string | undefined {
  if (task === "clustering") {
    return undefined;
  }
  const usable = task === "regression" ? columns.filter((c) => c.kind === "numeric") : columns;
  return usable.length > 0 ? usable[usable.length - 1].name : undefined;
}

export function defaultPreprocess(task: MlTask, columns: ColumnInfo[]): PreprocessSettings {
  return {
    task,
    target: pickTarget(task, columns),
    features: undefined,
    numeric_missing: "median",
    categorical_missing: "most_frequent",
    scaling: "standard",
    selection: "none",
    k: 5,
    variance_threshold: 0,
    drop_id_like: true,
  };
}