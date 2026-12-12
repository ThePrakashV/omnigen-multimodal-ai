"use client";

import { useState } from "react";
import { askByVoice, checkByVoice } from "@/lib/multimodalApi";
import type { Comparison, VoiceResult } from "@/lib/multimodalTypes";
import {
  ActionRow,
  Card,
  Chip,
  ConfSlider,
  ErrorBox,
  FilePicker,
  ImageWithBoxes,
  LimitList,
  sizeProblem,
  useObjectUrl,
  useRequest,
} from "./MultimodalParts";
import type { ImageTabProps } from "./MultimodalImageTabs";

type Mode = "ask" | "check";

const GROUPS: { key: keyof Omit<Comparison, "summary">; title: string; tone: "good" | "warn" | "bad" | "plain" }[] = [
  { key: "confirmed", title: "Matches the photo", tone: "good" },
  { key: "mentioned_not_detected", title: "Mentioned but not detected", tone: "warn" },
  { key: "detected_not_mentioned", title: "Detected but not mentioned", tone: "plain" },
  { key: "absence_consistent", title: "Said absent, not detected", tone: "good" },
  { key: "absence_contradicted", title: "Said absent, but detected", tone: "bad" },
];

export function VoiceTab(props: ImageTabProps) {
  const { token, onAuthExpired, limits, file, onFile, conf, onConf } = props;
  const preview = useObjectUrl(file);
  const request = useRequest<VoiceResult>(onAuthExpired);
  const [audio, setAudio] = useState<File | null>(null);
  const [mode, setMode] = useState<Mode>("ask");
  const [language, setLanguage] = useState("");
  const [localError, setLocalError] = useState<string | null>(null);

  const chooseImage = (next: File | null) => {
    request.reset();
    setLocalError(null);
    onFile(next);
  };

  const chooseAudio = (next: File | null) => {
    request.reset();
    setLocalError(null);
    setAudio(next);
  };

  const submit = () => {
    if (!file || !audio) {
      setLocalError("Image-um audio-um rendum select pannu.");
      return;
    }
    const problem =
      sizeProblem(file, limits.max_upload_bytes, "Image") ?? sizeProblem(audio, limits.max_audio_bytes, "Audio");
    if (problem) {
      setLocalError(problem);
      return;
    }
    setLocalError(null);
    const options = { conf, language: language || undefined };
    void request.run(async (signal): Promise<VoiceResult> => {
      if (mode === "ask") {
        return { mode: "ask", data: await askByVoice(token, file, audio, options, signal) };
      }
      return { mode: "check", data: await checkByVoice(token, file, audio, options, signal) };
    });
  };

  const result = request.result;

  return (
    <div className="flex flex-col gap-3">
      <FilePicker
        id="mm-voice-image"
        label="Image"
        accept="image/jpeg,image/png,image/webp,image/bmp"
        file={file}
        onFile={chooseImage}
        hint="JPEG, PNG, WebP or BMP."
      />
      <FilePicker
        id="mm-voice-audio"
        label="Audio (your voice)"
        accept="audio/*"
        file={audio}
        onFile={chooseAudio}
        hint="WAV, MP3, M4A, OGG or FLAC. Max 5 MB, English is understood best."
      />
      <fieldset className="flex flex-col gap-1">
        <legend className="text-sm font-medium">What is in the audio?</legend>
        <label className="flex items-center gap-2 text-sm">
          <input type="radio" name="mm-mode" checked={mode === "ask"} onChange={() => setMode("ask")} />
          A question about the image (example: how many people are there?)
        </label>
        <label className="flex items-center gap-2 text-sm">
          <input type="radio" name="mm-mode" checked={mode === "check"} onChange={() => setMode("check")} />
          A description of the image (I can see a person and a dog)
        </label>
      </fieldset>
      <div className="flex flex-col gap-1">
        <label htmlFor="mm-language" className="text-sm font-medium">
          Speech language
        </label>
        <select
          id="mm-language"
          value={language}
          onChange={(event) => setLanguage(event.target.value)}
          className="w-48 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-sm"
        >
          <option value="">Auto-detect</option>
          <option value="en">English (en)</option>
        </select>
      </div>
      <ConfSlider value={conf} onChange={onConf} />
      <ActionRow
        label={mode === "ask" ? "Ask by voice" : "Check my description"}
        busyLabel="Listening and looking..."
        loading={request.loading}
        onRun={submit}
        onCancel={request.cancel}
      />
      <ErrorBox message={localError ?? request.error} />
      {preview ? (
        <ImageWithBoxes src={preview} scene={result?.mode === "check" ? result.data.scene : null} />
      ) : null}

      {result ? (
        <div className="flex flex-col gap-3">
          <Card title="Transcript">
            <p className="text-sm">{result.data.transcript}</p>
            <p className="text-xs text-slate-400">
              Language {result.data.language} ({Math.round(result.data.language_probability * 100)}%),{" "}
              {result.data.audio_seconds} s audio. Whisper thappa kettirukkalaam, adhai inga check pannu.
            </p>
            {result.data.notes.map((note) => (
              <ErrorBox key={note} message={note} />
            ))}
          </Card>

          {result.mode === "ask" ? (
            <Card title="Answer">
              <p className="text-xs text-slate-400">Question used: {result.data.question}</p>
              <p className="text-base font-medium">{result.data.answer.answer}</p>
              <div className="flex flex-wrap gap-2">
                <Chip
                  tone={
                    result.data.answer.kind === "unsupported" || result.data.answer.kind === "unknown_object"
                      ? "warn"
                      : "good"
                  }
                >
                  {result.data.answer.kind}
                </Chip>
                {result.data.answer.evidence.map((item) => (
                  <Chip key={item}>{item}</Chip>
                ))}
              </div>
              <p className="text-xs text-slate-300">{result.data.summary}</p>
              <LimitList items={result.data.answer.limitations} />
            </Card>
          ) : (
            <Card title="Spoken objects versus the photo">
              <p className="text-sm">{result.data.comparison.summary}</p>
              {GROUPS.map((group) => {
                const items = result.data.comparison[group.key];
                return items.length > 0 ? (
                  <div key={group.key} className="flex flex-wrap items-center gap-2 text-xs">
                    <span className="w-48 text-slate-400">{group.title}</span>
                    {items.map((item) => (
                      <Chip key={item} tone={group.tone}>
                        {item}
                      </Chip>
                    ))}
                  </div>
                ) : null;
              })}
              <LimitList items={result.data.limitations} />
            </Card>
          )}

          <p className="text-xs text-slate-400">
            Whisper {result.data.timing.transcribe_ms} ms, detection {result.data.timing.detect_ms} ms (first request-la
            models load-um serum).
          </p>
        </div>
      ) : null}
    </div>
  );
}