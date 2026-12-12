// Phase 18: text-to-speech (Piper runs behind the backend)

export interface TtsStatus {
  voice_dir: string;
  default_voice: string;
  default_voice_exists: boolean;
  voices_found: number;
  loaded_voice: string | null;
}

export interface TtsVoice {
  name: string;
  language: string;
  sample_rate: number | null;
  speakers: number | null;
}

export interface TtsVoiceList {
  default_voice: string;
  voices: TtsVoice[];
}

export interface SpeakBody {
  text: string;
  // Empty or missing = the backend default voice
  voice?: string;
  // 0.5 to 2.0, 1.0 = normal
  speed?: number;
  // 0.1 to 2.0, 1.0 = normal
  volume?: number;
}