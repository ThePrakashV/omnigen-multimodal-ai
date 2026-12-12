// Shapes of the /multimodal API responses (Phase 22). They mirror backend src/schemas/multimodal.py.

export interface Box {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface SceneObject {
  index: number;
  name: string;
  label: string;
  confidence: number;
  box: Box;
  region: string;
  size: string;
}

export interface SceneRelation {
  subject: number;
  predicate: string;
  object: number;
  text: string;
}

export interface Scene {
  width: number;
  height: number;
  object_count: number;
  objects: SceneObject[];
  counts: Record<string, number>;
  relations: SceneRelation[];
  summary: string;
  dropped: number;
  limitations: string[];
}

export interface MultimodalStatus {
  vision: { model_path?: string; model_exists?: boolean; loaded?: boolean };
  features: Record<string, boolean>;
  limits: Record<string, number>;
  notes: string[];
}

// ---- image
export interface ImageAnalyzeResult {
  filename: string;
  conf_threshold: number;
  scene: Scene;
  elapsed_ms: number;
}

export interface Answer {
  kind: string;
  answer: string;
  value: boolean | number | null;
  evidence: string[];
  basis: string;
  limitations: string[];
}

export interface ImageAskResult {
  filename: string;
  question: string;
  conf_threshold: number;
  answer: Answer;
  summary: string;
  object_count: number;
  elapsed_ms: number;
}

// ---- video
export interface VideoInfo {
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration_seconds: number;
}

export interface VideoSampling {
  requested_every_seconds: number;
  effective_every_seconds: number;
  frames_planned: number;
  frames_analyzed: number;
  max_frame_side: number;
}

export interface VideoFrame {
  index: number;
  time_seconds: number;
  object_count: number;
  counts: Record<string, number>;
  detect_ms: number;
}

export interface VideoLabel {
  label: string;
  frames_present: number;
  share_of_frames: number;
  first_seen_seconds: number;
  last_seen_seconds: number;
  max_count: number;
}

export interface VideoEvent {
  time_seconds: number;
  label: string;
  event: string;
}

export interface VideoPeakFrame {
  index: number;
  time_seconds: number;
  object_count: number;
  scene: Scene;
}

export interface VideoTiming {
  decode_ms_total: number;
  detect_ms_total: number;
  detect_ms_avg: number;
  detect_ms_max: number;
  total_ms: number;
  seconds_per_video_second: number;
}

export interface VideoAnalyzeResult {
  filename: string;
  conf_threshold: number;
  video: VideoInfo;
  sampling: VideoSampling;
  frames: VideoFrame[];
  labels: VideoLabel[];
  events: VideoEvent[];
  events_truncated: boolean;
  peak_frame: VideoPeakFrame | null;
  timing: VideoTiming;
  truncated: boolean;
  truncated_reason: string | null;
  limitations: string[];
}

// ---- audio + image
export interface VoiceTiming {
  transcribe_ms: number;
  detect_ms: number;
}

export interface AudioImageAskResult {
  image_filename: string;
  audio_filename: string;
  language: string;
  language_probability: number;
  audio_seconds: number;
  transcript: string;
  question: string;
  conf_threshold: number;
  answer: Answer;
  summary: string;
  object_count: number;
  timing: VoiceTiming;
  notes: string[];
}

export interface Mention {
  label: string;
  negated: boolean;
}

export interface Comparison {
  confirmed: string[];
  mentioned_not_detected: string[];
  detected_not_mentioned: string[];
  absence_consistent: string[];
  absence_contradicted: string[];
  summary: string;
}

export interface AudioImageCheckResult {
  image_filename: string;
  audio_filename: string;
  language: string;
  language_probability: number;
  audio_seconds: number;
  transcript: string;
  conf_threshold: number;
  mentions: Mention[];
  comparison: Comparison;
  scene: Scene;
  timing: VoiceTiming;
  notes: string[];
  limitations: string[];
}

export type VoiceResult =
  | { mode: "ask"; data: AudioImageAskResult }
  | { mode: "check"; data: AudioImageCheckResult };