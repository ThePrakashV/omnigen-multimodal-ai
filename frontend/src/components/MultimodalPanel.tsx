"use client";

import { useEffect, useState } from "react";
import { fetchMultimodalStatus } from "@/lib/multimodalApi";
import type { MultimodalStatus } from "@/lib/multimodalTypes";
import { ApiError } from "@/lib/api";
import { AskTab, ImageSceneTab } from "./MultimodalImageTabs";
import { Chip, ErrorBox, formatBytes } from "./MultimodalParts";
import { VideoTab } from "./MultimodalVideoTab";
import { VoiceTab } from "./MultimodalVoiceTab";

type TabId = "image" | "ask" | "video" | "voice";

const TABS: { id: TabId; label: string }[] = [
  { id: "image", label: "Image scene" },
  { id: "ask", label: "Ask (text)" },
  { id: "video", label: "Video" },
  { id: "voice", label: "Voice + image" },
];

const FEATURE_LABELS: Record<string, string> = {
  image_scene: "Image scene",
  image_question_rules: "Questions (rules)",
  video: "Video",
  audio_image: "Audio + image",
  vision_language_model: "Vision-language model",
};

interface Props {
  token: string;
  onAuthExpired: () => void;
}

export default function MultimodalPanel({ token, onAuthExpired }: Props) {
  const [tab, setTab] = useState<TabId>("image");
  const [status, setStatus] = useState<MultimodalStatus | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  // The image and the confidence are shared by the Image, Ask and Voice tabs.
  const [image, setImage] = useState<File | null>(null);
  const [conf, setConf] = useState(0.25);

  useEffect(() => {
    let cancelled = false;
    fetchMultimodalStatus(token)
      .then((data) => {
        if (!cancelled) {
          setStatus(data);
        }
      })
      .catch((err: unknown) => {
        if (cancelled) {
          return;
        }
        if (err instanceof ApiError && err.status === 401) {
          onAuthExpired();
        } else {
          setStatusError(err instanceof Error ? err.message : "Status load aagala");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [token, onAuthExpired]);

  const limits = status?.limits ?? {};
  const common = { token, onAuthExpired, limits, file: image, onFile: setImage, conf, onConf: setConf };

  return (
    <div className="flex flex-col gap-4">
      <section aria-label="Studio status" className="flex flex-col gap-2 rounded-lg border border-slate-700 p-3">
        <ErrorBox message={statusError} />
        {status ? (
          <>
            <div className="flex flex-wrap gap-2">
              {Object.entries(status.features).map(([key, on]) => (
                <Chip key={key} tone={on ? "good" : "plain"}>
                  {FEATURE_LABELS[key] ?? key}: {on ? "on" : "not built"}
                </Chip>
              ))}
            </div>
            <p className="text-xs text-slate-400">
              Vision model: {status.vision.model_exists ? "found" : "NOT found"},{" "}
              {status.vision.loaded ? "loaded" : "not loaded yet (first request-la load aagum)"}. Limits: image{" "}
              {formatBytes(limits.max_upload_bytes ?? 0)}, video {formatBytes(limits.max_video_bytes ?? 0)} /{" "}
              {limits.max_video_seconds ?? 0} s, audio {formatBytes(limits.max_audio_bytes ?? 0)}.
            </p>
            <ul className="list-disc pl-5 text-xs text-slate-400">
              {status.notes.map((note) => (
                <li key={note}>{note}</li>
              ))}
            </ul>
          </>
        ) : statusError ? null : (
          <p className="text-xs text-slate-400">Status loading...</p>
        )}
      </section>

      <div role="tablist" aria-label="Multimodal tools" className="flex flex-wrap gap-2">
        {TABS.map((item) => (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={tab === item.id}
            onClick={() => setTab(item.id)}
            className={`rounded-lg border px-3 py-1 text-sm ${
              tab === item.id
                ? "border-indigo-500 bg-indigo-950 text-indigo-200"
                : "border-slate-700 hover:bg-slate-800"
            }`}
          >
            {item.label}
          </button>
        ))}
      </div>

      <div role="tabpanel">
        {tab === "image" ? <ImageSceneTab {...common} /> : null}
        {tab === "ask" ? <AskTab {...common} /> : null}
        {tab === "video" ? (
          <VideoTab token={token} onAuthExpired={onAuthExpired} limits={limits} conf={conf} onConf={setConf} />
        ) : null}
        {tab === "voice" ? <VoiceTab {...common} /> : null}
      </div>
    </div>
  );
}