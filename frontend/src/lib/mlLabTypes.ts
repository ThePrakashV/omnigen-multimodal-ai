// Types of the ML Research Laboratory API (Phase 23). They mirror the backend JSON.

export type MlTask = "classification" | "regression" | "clustering";

export interface ColumnInfo {
  name: string;
  kind: "numeric" | "boolean" | "categorical";
  missing: number;
  missing_pct: number;
  unique: number;
}

export interface DatasetProfileSummary {
  rows: number;
  columns: number;
  missing_cells: number;
  duplicate_rows: number;
  column_info: ColumnInfo[];
  warnings: string[];
}

export interface DatasetMeta {
  id: string;
  name: string;
  created_at: string;
  size_bytes: number;
  profile: DatasetProfileSummary;
}

// Full profile from the Phase 11 Data Engine (GET /ml/datasets/{id}/profile)
export interface ProfileColumn {
  name: string;
  kind: string;
  missing: number;
  missing_pct: number;
  unique: number;
  stats: {
    min: number | null;
    max: number | null;
    mean: number | null;
    median: number | null;
    std: number | null;
  } | null;
  histogram: { edges: number[]; counts: number[] } | null;
  top_values: { value: string; count: number }[];
}

export interface ProfileReport {
  rows: number;
  column_count: number;
  duplicate_rows: number;
  missing_cells: number;
  columns: ProfileColumn[];
  correlation: { columns: string[]; matrix: (number | null)[][] } | null;
  preview: { columns: string[]; rows: (string | null)[][] };
}

export type ParamSpec =
  | { type: "int" | "float"; min: number; max: number; default: number }
  | { type: "choice"; choices: string[]; default: string };

export interface MlStatus {
  limits: {
    max_upload_bytes: number;
    max_rows: number;
    max_columns: number;
    max_datasets_per_user: number;
    max_active_jobs_per_user: number;
    max_queue: number;
  };
  preprocessing: {
    tasks: MlTask[];
    numeric_missing: string[];
    categorical_missing: string[];
    scaling: string[];
    selection: string[];
    max_categories: number;
    min_rows: number;
  };
  algorithms: Record<MlTask, Record<string, Record<string, ParamSpec>>>;
}

export interface PreprocessSettings {
  task: MlTask;
  target?: string;
  features?: string[];
  numeric_missing: string;
  categorical_missing: string;
  scaling: string;
  selection: string;
  k: number;
  variance_threshold: number;
  drop_id_like: boolean;
}

export interface TrainingSettings {
  algorithm: string;
  params: Record<string, number | string>;
  test_size?: number;
  random_state: number;
}

export interface PreviewResult {
  task: MlTask;
  target: string | null;
  rows_in: number;
  rows_used: number;
  numeric_features: string[];
  categorical_features: string[];
  features_after_encoding: number;
  features_kept: number;
  kept_names: string[];
  notes: string[];
  scores: { feature: string; score: number | null }[] | null;
  preview_only: boolean;
}

export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";

export interface JobSummary {
  id: string;
  status: JobStatus;
  cancel_requested: boolean;
  dataset_id: string;
  dataset_name: string;
  task: MlTask;
  algorithm: string;
  created_at: number;
  finished_at: number | null;
  elapsed_ms: number | null;
  error_code: string | null;
  error: string | null;
  run_id: string | null;
  tracking_error: string | null;
  metrics: Record<string, number | null> | null;
}

export interface TrainResult {
  task: MlTask;
  algorithm: string;
  params: Record<string, number | string>;
  target: string | null;
  rows_in: number;
  rows_used: number;
  features: { numeric: string[]; categorical: string[] };
  preprocessing: {
    numeric_missing: string;
    categorical_missing: string;
    scaling: string;
    selection: string;
  };
  split: {
    test_size: number;
    random_state: number;
    train_rows: number;
    test_rows: number;
    stratified: boolean;
  } | null;
  metrics: Record<string, number | null>;
  charts: {
    confusion_matrix?: { labels: string[]; matrix: number[][] };
    predicted_vs_actual?: { actual: number | null; predicted: number | null }[];
    residual_histogram?: { edges: (number | null)[]; counts: number[] };
    importances?: { kind: string; items: { feature: string; importance: number | null }[] };
    cluster_sizes?: Record<string, number>;
    projection?: { x: number | null; y: number | null; cluster: number }[];
    explained_variance?: (number | null)[];
  };
  notes: string[];
  train_seconds: number;
}

export interface JobResult {
  job: JobSummary;
  result: TrainResult;
}

export interface RunSummary {
  run_id: string;
  name: string | null;
  status: string;
  started_at_ms: number | null;
  dataset_id: string | null;
  dataset_name: string | null;
  task: MlTask | null;
  algorithm: string | null;
  params: Record<string, string>;
  metrics: Record<string, number>;
}

export interface RunDetail extends RunSummary {
  result: TrainResult | null;
}

export const FINISHED: JobStatus[] = ["succeeded", "failed", "cancelled"];