// Frames sent by the backend voice socket (Phase 19, /api/v1/voice/ws).
export type VoiceEvent =
  | { type: "ready"; sample_rate: number; frame_bytes: number }
  | { type: "speech_start" }
  | { type: "speech_end" }
  | { type: "wake"; score: number }
  | { type: "armed" }
  | { type: "command"; text: string }
  | { type: "no_wake" }
  | { type: "armed_timeout" }
  | { type: "command_empty" }
  | { type: "busy" }
  | { type: "error"; code: string; message: string }
  | { type: "pong" }
  | { type: "reset_done" };

export type VoiceState = "off" | "starting" | "listening" | "error";

// idle: waiting for "Hey OmniGen", hearing: speech detected,
// processing: Whisper is working, armed: wake heard, next sentence is the command.
export type VoicePhase = "idle" | "hearing" | "processing" | "armed";