"use client";

import { useState } from "react";
import { analyzeImage, askImage } from "@/lib/multimodalApi";
import type { ImageAnalyzeResult, ImageAskResult } from "@/lib/multimodalTypes";
import {
  ActionRow,
  Card,
  Chip,
  ConfSlider,
  ErrorBox,
  FilePicker,
  ImageWithBoxes,
  LimitList,
  SceneView,
  sizeProblem,
  useObjectUrl,
  useRequest,
} from "./MultimodalParts";

export interface ImageTabProps {
  token: string;
  onAuthExpired: () => void;
  limits: Record<string, number>;
  file: File | null;
  onFile: (file: File | null) => void;
  conf: number;
  onConf: (value: number) => void;
}

const IMAGE_TYPES = "image/jpeg,image/png,image/webp,image/bmp";

export function ImageSceneTab(props: ImageTabProps) {
  const { token, onAuthExpired, limits, file, onFile, conf, onConf } = props;
  const preview = useObjectUrl(file);
  const request = useRequest<ImageAnalyzeResult>(onAuthExpired);
  const [localError, setLocalError] = useState<string | null>(null);

  const choose = (next: File | null) => {
    request.reset();
    setLocalError(null);
    onFile(next);
  };

  const submit = () => {
    if (!file) {
      setLocalError("Mudhalil oru image select pannu.");
      return;
    }
    const problem = sizeProblem(file, limits.max_upload_bytes, "Image");
    if (problem) {
      setLocalError(problem);
      return;
    }
    setLocalError(null);
    void request.run((signal) => analyzeImage(token, file, conf, signal));
  };

  return (
    <div className="flex flex-col gap-3">
      <FilePicker
        id="mm-image"
        label="Image"
        accept={IMAGE_TYPES}
        file={file}
        onFile={choose}
        hint="JPEG, PNG, WebP or BMP."
      />
      <ConfSlider value={conf} onChange={onConf} />
      <ActionRow label="Analyze scene" busyLabel="Analyzing..." loading={request.loading} onRun={submit} onCancel={request.cancel} />
      <ErrorBox message={localError ?? request.error} />
      {preview ? <ImageWithBoxes src={preview} scene={request.result?.scene ?? null} /> : null}
      {request.result ? (
        <Card title="Scene">
          <SceneView scene={request.result.scene} />
          <p className="text-xs text-slate-400">
            Detection {request.result.elapsed_ms} ms (first request-la model load-um serum).
          </p>
        </Card>
      ) : null}
    </div>
  );
}

const EXAMPLES = [
  "how many people are there?",
  "is there a car?",
  "where is the person?",
  "what do you see?",
];

export function AskTab(props: ImageTabProps) {
  const { token, onAuthExpired, limits, file, onFile, conf, onConf } = props;
  const preview = useObjectUrl(file);
  const request = useRequest<ImageAskResult>(onAuthExpired);
  const [question, setQuestion] = useState("");
  const [localError, setLocalError] = useState<string | null>(null);

  const choose = (next: File | null) => {
    request.reset();
    setLocalError(null);
    onFile(next);
  };

  const submit = () => {
    if (!file) {
      setLocalError("Mudhalil oru image select pannu.");
      return;
    }
    if (!question.trim()) {
      setLocalError("Question type pannu.");
      return;
    }
    const problem = sizeProblem(file, limits.max_upload_bytes, "Image");
    if (problem) {
      setLocalError(problem);
      return;
    }
    setLocalError(null);
    void request.run((signal) => askImage(token, file, question.trim(), conf, signal));
  };

  const answer = request.result?.answer ?? null;

  return (
    <div className="flex flex-col gap-3">
      <FilePicker
        id="mm-ask-image"
        label="Image"
        accept={IMAGE_TYPES}
        file={file}
        onFile={choose}
        hint="JPEG, PNG, WebP or BMP."
      />
      <div className="flex flex-col gap-1">
        <label htmlFor="mm-question" className="text-sm font-medium">
          Question (English)
        </label>
        <input
          id="mm-question"
          type="text"
          maxLength={300}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm"
          placeholder="how many people are there?"
        />
        <div className="flex flex-wrap gap-2">
          {EXAMPLES.map((example) => (
            <button
              key={example}
              type="button"
              onClick={() => setQuestion(example)}
              className="rounded-full border border-slate-700 px-2 py-0.5 text-xs hover:bg-slate-800"
            >
              {example}
            </button>
          ))}
        </div>
      </div>
      <ConfSlider value={conf} onChange={onConf} />
      <ActionRow label="Ask" busyLabel="Thinking..." loading={request.loading} onRun={submit} onCancel={request.cancel} />
      <ErrorBox message={localError ?? request.error} />
      {preview ? <ImageWithBoxes src={preview} scene={null} /> : null}
      {request.result && answer ? (
        <Card title="Answer">
          <p className="text-base font-medium">{answer.answer}</p>
          <div className="flex flex-wrap gap-2">
            <Chip tone={answer.kind === "unsupported" || answer.kind === "unknown_object" ? "warn" : "good"}>
              {answer.kind}
            </Chip>
            {answer.evidence.map((item) => (
              <Chip key={item}>{item}</Chip>
            ))}
          </div>
          <p className="text-xs text-slate-300">{request.result.summary}</p>
          <LimitList items={answer.limitations} />
        </Card>
      ) : null}
    </div>
  );
}