// Types of the Phase 24 routes that come after training: export, attention, history,
// pretrained models and the ML Lab bridge. They mirror the backend JSON.
import type { DlTask, JobSummary, ModelSettings, Resources, TrainResult } from "./dlTypes";

export interface OnnxVerification {
  passed: boolean;
  max_abs_diff: number | null;
  tolerance: number;
  rows: number;
  opset: number | null;
  runtime: string;
  same_predictions?: number;
}

export interface ExportInfo {
  job_id: string;
  created_at: number;
  parameters: number | null;
  class_names: string[] | null;
  metrics: Record<string, number> | null;
  weights_format: string;
  onnx: {
    available: boolean;
    exporter?: string;
    torch?: string;
    error?: string;
    verification?: OnnxVerification;
  };
  files: { weights: number | null; onnx: number | null; meta: number | null };
}

export type ExportKind = "weights" | "onnx" | "meta";

export interface AttentionSample {
  values: number[][];
  target: string | number;
  prediction: string | number;
}

export interface AttentionReport {
  task: DlTask;
  heads: string;
  blocks: number;
  sequence_length: number;
  samples: AttentionSample[];
  // attention[block][sample] is a (time x time) table
  attention: number[][][][];
}

export interface RunSummary {
  run_id: string;
  name: string | null;
  status: string;
  started_at_ms: number;
  arch: string | null;
  task: string | null;
  dataset: string | null;
  params: Record<string, string>;
  metrics: Record<string, number>;
}

export interface RunDetail extends RunSummary {
  result: TrainResult | null;
}

export interface PretrainedModel {
  name: string;
  kind: "onnx" | "pytorch_pickle";
  size_bytes: number;
  inspectable: boolean;
}

export interface TensorInfo {
  name: string;
  type: string;
  shape: (number | null)[] | null;
}

export interface PretrainedInspect {
  name: string;
  kind: string;
  size_bytes: number;
  inspected: boolean;
  reason?: string;
  ir_version?: number;
  opset?: number | null;
  producer?: string | null;
  inputs?: TensorInfo[];
  outputs?: TensorInfo[];
  nodes?: number;
  parameters?: number;
  operators?: Record<string, number>;
}

export interface PretrainedBenchmark {
  name: string;
  runs: number;
  input_shapes: number[][];
  output_shapes: number[][];
  load_and_warmup_ms: number;
  mean_ms: number;
  median_ms: number;
  min_ms: number;
  max_ms: number;
  p95_ms: number;
  per_second: number | null;
  resources: Resources;
  note: string;
}

export interface CompareModel {
  model: string;
  kind: "deep_learning" | "ml_lab";
  metrics: Record<string, number>;
  test_rows: number;
  train_seconds: number | null;
  notes: string[];
}

export interface Comparison {
  task: DlTask;
  primary_metric: string;
  same_split: boolean;
  split: { test_size: number; random_state: number; test_rows: number };
  best_by_primary_metric: string;
  models: CompareModel[];
  notes: string[];
}

export interface MlLabJobBody {
  dataset_id: string;
  preprocess: unknown;
  model: ModelSettings;
  training: {
    epochs: number;
    batch_size: number;
    learning_rate: number;
    optimizer: string;
    seed: number;
  };
  test_size?: number;
  random_state?: number;
}

export type { JobSummary };