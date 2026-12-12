export interface User {
  id: number;
  email: string;
  full_name?: string;
  role: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
}

export interface ProviderStatus {
  name: string;
  enabled: boolean;
  reachable: boolean | null;
}

export interface ProvidersResponse {
  default: string;
  providers: ProviderStatus[];
}

// Phase 6: documents and RAG
export type DocStatus = "processing" | "ready" | "failed";

export interface DocumentInfo {
  id: string;
  filename: string;
  file_type: string;
  size_bytes: number;
  status: DocStatus;
  error: string | null;
  chunks: number;
  created_at: string;
}

export interface RagSource {
  doc_id: string;
  filename: string;
  page: number | null;
  score: number;
  snippet: string;
}

export interface DocStatusFrame {
  type: "doc_status";
  doc_id: string;
  filename: string;
  status: DocStatus;
  progress: number;
  message: string;
}

// Phase 7: long-term memory
export type MemoryKind = "fact" | "episode";

export interface MemoryInfo {
  id: number;
  kind: string;
  content: string;
  created_at: string;
}

export interface MemoryHit {
  id: number;
  kind: string;
  content: string;
  score: number;
}

// Phase 8: vision
export type VisionOp = "grayscale" | "blur" | "edges" | "resize";

export interface VisionBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface VisionDetection {
  class_id: number;
  label: string;
  confidence: number;
  box: VisionBox;
}

export interface VisionResult {
  filename: string;
  width: number;
  height: number;
  conf_threshold: number;
  count: number;
  detections: VisionDetection[];
  elapsed_ms: number;
}

// Phase 9: image generation (ComfyUI behind the backend)
export type ImageJobStatus =
  | "queued"
  | "running"
  | "succeeded"
  | "failed"
  | "cancelled";

export interface ImageJob {
  job_id: string;
  status: ImageJobStatus;
  prompt: string;
  negative_prompt: string;
  width: number;
  height: number;
  steps: number;
  cfg: number;
  seed: number;
  step: number;
  max_steps: number;
  elapsed_ms: number | null;
  error_code: string | null;
  error: string | null;
  created_at: number;
  finished_at: number | null;
  image_url: string | null;
}

export interface ImageJobList {
  count: number;
  jobs: ImageJob[];
}

export interface ImageEngineStatus {
  base_url: string;
  reachable: boolean;
  checkpoint: string;
  checkpoint_available: boolean;
  message: string;
}

export interface ImageGenerateBody {
  prompt: string;
  negative_prompt?: string;
  width?: number;
  height?: number;
  steps?: number;
  cfg?: number;
  seed?: number;
}

// Frames the backend pushes for image jobs (the chat page ignores them).
export type ImageFrame =
  | { type: "image_status"; job_id: string; status: ImageJobStatus }
  | { type: "image_progress"; job_id: string; step: number; max_steps: number }
  | {
      type: "image_done";
      job_id: string;
      image_url: string | null;
      elapsed_ms: number | null;
    }
  | { type: "image_error"; job_id: string; code: string; message: string }
  | { type: "image_cancelled"; job_id: string };

// Phase 11: data analysis (CSV report from the backend)
export type DataColumnKind = "numeric" | "boolean" | "text";

export interface DataHistogram {
  edges: number[];
  counts: number[];
}

export interface DataNumericStats {
  min: number | null;
  max: number | null;
  mean: number | null;
  median: number | null;
  std: number | null;
}

export interface DataValueCount {
  value: string;
  count: number;
}

export interface DataColumn {
  name: string;
  kind: DataColumnKind;
  missing: number;
  missing_pct: number;
  unique: number;
  stats: DataNumericStats | null;
  histogram: DataHistogram | null;
  top_values: DataValueCount[];
}

export interface DataCorrelation {
  columns: string[];
  matrix: (number | null)[][];
}

export interface DataPreview {
  columns: string[];
  rows: (string | null)[][];
}

export interface DataReport {
  filename: string;
  rows: number;
  column_count: number;
  duplicate_rows: number;
  missing_cells: number;
  columns: DataColumn[];
  correlation: DataCorrelation | null;
  preview: DataPreview;
  elapsed_ms: number;
}

export type ChatRole = "system" | "user" | "assistant";

// Phase 7: stored short-term history of one conversation
export interface ConversationData {
  conversation_id: string;
  messages: { role: ChatRole; content: string }[];
}

export interface ChatMessage {
  id: string;
  role: ChatRole;
  content: string;
  // Set only on assistant messages answered with document Q&A (RAG).
  sources?: RagSource[];
  // Set only when the answer came from the response cache (CAG).
  cached?: boolean;
  // Set only when long-term memories were added to the prompt (MAG).
  memories?: MemoryHit[];
  // Set only when approved knowledge graph facts were added to the prompt (Phase 32D).
  facts?: FactHit[];
}

export interface FactHit {
  id: number;
  text: string;
}

export type ConnectionStatus =
  | "connecting"
  | "open"
  | "reconnecting"
  | "replaced";

// Frames the backend sends over the WebSocket (see Phase 3, 4, 6 and 7 docs).
export type ServerFrame =
  | {
      type: "connected";
      user: string;
      role: string;
      heartbeat_interval_seconds: number;
    }
  | { type: "ping" }
  | { type: "pong" }
  | { type: "echo"; data?: unknown }
  | { type: "error"; code: string; message: string }
  | { type: "chat_start"; id: string; provider: string; cached?: boolean }
  | { type: "chat_token"; id: string; token: string }
  | { type: "chat_end"; id: string }
  | { type: "chat_cancelled"; id: string }
  | { type: "chat_error"; id?: string; code: string; message: string }
  | { type: "rag_sources"; id: string; sources: RagSource[] }
  | { type: "memory_used"; id: string; memories: MemoryHit[] }
  | { type: "facts_used"; id: string; facts: FactHit[] }
  | DocStatusFrame;