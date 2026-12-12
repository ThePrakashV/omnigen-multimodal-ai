// Types of the Deep Learning Studio API (Phase 24). They mirror the backend JSON.

export type DlTask = "classification" | "regression";
export type DlArch = "ann" | "cnn" | "rnn" | "lstm" | "transformer";
export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";

export const FINISHED: JobStatus[] = ["succeeded", "failed", "cancelled"];

export interface DatasetChoice {
  name: string;
  title: string;
  task: DlTask;
  archs: DlArch[];
  description: string;
}

export interface ModelDefaults {
  arch: DlArch;
  task: DlTask;
  dropout: number;
  hidden_sizes?: number[];
  activation?: string;
  channels?: number[];
  hidden_size?: number;
  num_layers?: number;
  d_model?: number;
  n_heads?: number;
  ff_dim?: number;
}

export interface DlStatus {
  limits: {
    max_epochs: number;
    max_batch_size: number;
    max_params: number;
    torch_threads: number;
    max_active_jobs_per_user: number;
    max_queue: number;
  };
  architectures: DlArch[];
  tasks: DlTask[];
  activations: string[];
  model_defaults: Record<DlArch, ModelDefaults>;
  model_limits: {
    max_hidden_layers: number;
    max_width: number;
    max_conv_layers: number;
    max_channels: number;
    max_recurrent_hidden: number;
    max_recurrent_layers: number;
    max_d_model: number;
    max_encoder_layers: number;
    max_ff_dim: number;
    max_dropout: number;
    heads: number[];
  };
  training: {
    optimizers: string[];
    learning_rate: { min: number; max: number; default: number };
    defaults: {
      epochs: number;
      batch_size: number;
      learning_rate: number;
      optimizer: string;
      seed: number;
    };
  };
  datasets: DatasetChoice[];
}

// What the page sends (the backend checks every value again, strictly)
export type ModelSettings = ModelDefaults;

export interface TrainingSettings {
  dataset: string;
  epochs: number;
  batch_size: number;
  learning_rate: number;
  optimizer: string;
  seed: number;
}

export interface EpochRow {
  epoch: number;
  train_loss: number;
  val_loss: number;
  train_metric: number;
  val_metric: number;
  seconds: number;
}

export interface Resources {
  available: boolean;
  wall_seconds: number;
  threads: number | null;
  cpu_cores: number;
  samples: number;
  start_rss_mb: number | null;
  peak_rss_mb: number | null;
  avg_cpu_percent: number | null;
  peak_cpu_percent: number | null;
}

export interface JobSummary {
  id: string;
  status: JobStatus;
  cancel_requested: boolean;
  arch: DlArch;
  task: DlTask;
  dataset: string;
  source: {
    kind: string;
    dataset_id: string;
    dataset_name: string | null;
    task: DlTask;
    target: string;
    test_size: number;
    random_state: number;
  } | null;
  epochs: number;
  epochs_done: number;
  history: EpochRow[];
  created_at: number;
  finished_at: number | null;
  elapsed_ms: number | null;
  error_code: string | null;
  error: string | null;
  run_id: string | null;
  tracking_error: string | null;
  metrics: Record<string, number> | null;
  notes: string[] | null;
  resources: Resources | null;
}

export interface TrainResult {
  kind: string;
  arch: DlArch;
  task: DlTask;
  dataset: {
    name: string;
    task: DlTask;
    input_shape: number[];
    output_dim: number;
    class_names: string[] | null;
    n_train: number;
    n_val: number;
  };
  model: { parameters: number; structure: string[] };
  metric_name: string;
  history: EpochRow[];
  epochs_done: number;
  best_epoch: number;
  metrics: Record<string, number>;
  notes: string[];
  resources: Resources;
  train_seconds: number;
  class_names?: string[] | null;
  confusion_matrix?: number[][];
}

export interface JobResult {
  job: JobSummary;
  result: TrainResult;
}