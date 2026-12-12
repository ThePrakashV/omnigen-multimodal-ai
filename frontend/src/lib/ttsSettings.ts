// Voice choices are remembered in this browser, so the Voice page and the
// chat Speak button (Phase 18, step 4B) use the same voice, speed and volume.

const STORAGE_KEY = "omnigen_tts_settings";

export interface TtsSettings {
  // Empty string = the backend default voice
  voice: string;
  speed: number;
  volume: number;
}

export const DEFAULT_TTS_SETTINGS: TtsSettings = {
  voice: "",
  speed: 1,
  volume: 1,
};

function pick(value: unknown, min: number, max: number, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value)
    ? Math.min(max, Math.max(min, value))
    : fallback;
}

export function loadTtsSettings(): TtsSettings {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_TTS_SETTINGS;
    const data: unknown = JSON.parse(raw);
    if (!data || typeof data !== "object") return DEFAULT_TTS_SETTINGS;
    const obj = data as Record<string, unknown>;
    return {
      voice:
        typeof obj.voice === "string" && /^[A-Za-z0-9_-]{0,80}$/.test(obj.voice)
          ? obj.voice
          : "",
      speed: pick(obj.speed, 0.5, 2, 1),
      volume: pick(obj.volume, 0.1, 2, 1),
    };
  } catch {
    // storage blocked or broken JSON: use the defaults
    return DEFAULT_TTS_SETTINGS;
  }
}

export function saveTtsSettings(settings: TtsSettings): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
  } catch {
    // storage blocked: the choice just is not remembered
  }
}