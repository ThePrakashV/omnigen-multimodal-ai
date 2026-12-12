"use client";

import { useState } from "react";
import { analyzeVideo } from "@/lib/multimodalApi";
import type { VideoAnalyzeResult } from "@/lib/multimodalTypes";
import {
  ActionRow,
  Card,
  Chip,
  ConfSlider,
  ErrorBox,
  FilePicker,
  LimitList,
  SceneView,
  percent,
  sizeProblem,
  useRequest,
} from "./MultimodalParts";

interface VideoTabProps {
  token: string;
  onAuthExpired: () => void;
  limits: Record<string, number>;
  conf: number;
  onConf: (value: number) => void;
}

// The first analysed frame includes loading the model, so show it apart from the others.
function steadyAverage(result: VideoAnalyzeResult): number | null {
  const rest = result.frames.slice(1);
  if (rest.length === 0) {
    return null;
  }
  return rest.reduce((sum, frame) => sum + frame.detect_ms, 0) / rest.length;
}

function countsText(counts: Record<string, number>): string {
  const parts = Object.entries(counts).map(([label, count]) => `${label} ${count}`);
  return parts.length > 0 ? parts.join(", ") : "-";
}

export function VideoTab({ token, onAuthExpired, limits, conf, onConf }: VideoTabProps) {
  const request = useRequest<VideoAnalyzeResult>(onAuthExpired);
  const [file, setFile] = useState<File | null>(null);
  const [everySeconds, setEverySeconds] = useState(1);
  const [maxFrames, setMaxFrames] = useState(20);
  const [localError, setLocalError] = useState<string | null>(null);

  const maxFramesLimit = limits.max_sampled_frames ?? 60;

  const choose = (next: File | null) => {
    request.reset();
    setLocalError(null);
    setFile(next);
  };

  const submit = () => {
    if (!file) {
      setLocalError("Mudhalil oru video select pannu.");
      return;
    }
    const problem = sizeProblem(file, limits.max_video_bytes, "Video");
    if (problem) {
      setLocalError(problem);
      return;
    }
    setLocalError(null);
    void request.run((signal) =>
      analyzeVideo(token, file, { everySeconds, maxFrames, conf }, signal),
    );
  };

  const result = request.result;
  const steady = result ? steadyAverage(result) : null;

  return (
    <div className="flex flex-col gap-3">
      <FilePicker
        id="mm-video"
        label="Video"
        accept="video/mp4,video/quicktime,video/webm,video/x-matroska,video/x-msvideo"
        file={file}
        onFile={choose}
        hint={`MP4 best. Max ${limits.max_video_seconds ?? 30} seconds. Audio ignore pannum.`}
      />
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="flex flex-col gap-1">
          <label htmlFor="mm-every" className="text-sm font-medium">
            Frame every {everySeconds} s
          </label>
          <input
            id="mm-every"
            type="range"
            min={0.25}
            max={10}
            step={0.25}
            value={everySeconds}
            onChange={(event) => setEverySeconds(Number(event.target.value))}
          />
        </div>
        <div className="flex flex-col gap-1">
          <label htmlFor="mm-frames" className="text-sm font-medium">
            Max frames: {maxFrames}
          </label>
          <input
            id="mm-frames"
            type="range"
            min={1}
            max={maxFramesLimit}
            step={1}
            value={maxFrames}
            onChange={(event) => setMaxFrames(Number(event.target.value))}
          />
        </div>
      </div>
      <ConfSlider value={conf} onChange={onConf} />
      <ActionRow label="Analyze video" busyLabel="Analyzing video..." loading={request.loading} onRun={submit} onCancel={request.cancel} />
      <ErrorBox message={localError ?? request.error} />

      {result ? (
        <div className="flex flex-col gap-3">
          <Card title="Video">
            <p className="text-sm">
              {result.video.width}x{result.video.height} at {result.video.fps} fps, {result.video.frame_count} frames,{" "}
              {result.video.duration_seconds} s
            </p>
            <p className="text-sm">
              {result.sampling.frames_analyzed} of {result.sampling.frames_planned} sampled frames analysed (about every{" "}
              {result.sampling.effective_every_seconds} s). Intha frames mattum dhaan paakkappattadhu, ellaa frames illa.
            </p>
            {result.truncated ? (
              <ErrorBox
                message={`Partial result: ${result.truncated_reason ?? "stopped early"}. Ellaa frames analyse aagala.`}
              />
            ) : null}
          </Card>

          <Card title="Objects over time">
            <ul className="flex flex-col gap-2">
              {result.labels.map((item) => (
                <li key={item.label} className="flex flex-col gap-1 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-medium">{item.label}</span>
                    <span className="text-slate-400">
                      {item.frames_present}/{result.sampling.frames_analyzed} frames ({percent(item.share_of_frames)}),{" "}
                      {item.first_seen_seconds}s to {item.last_seen_seconds}s, max {item.max_count} at once
                    </span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded bg-slate-800">
                    <div className="h-2 bg-indigo-500" style={{ width: percent(item.share_of_frames) }} />
                  </div>
                </li>
              ))}
              {result.labels.length === 0 ? <li className="text-xs text-slate-400">Entha object-um detect aagala.</li> : null}
            </ul>
            <p className="text-xs text-amber-300">
              Frame-to-frame label maaritte irundha (flicker), adhu low-confidence false detections-a irukkalaam.
              Confidence adhigam pannittu thirumba try pannu.
            </p>
          </Card>

          <Card title="Events">
            {result.events.length === 0 ? (
              <p className="text-xs text-slate-400">No events.</p>
            ) : (
              <ul className="max-h-48 overflow-y-auto text-xs">
                {result.events.map((event, index) => (
                  <li key={`${event.time_seconds}-${event.label}-${event.event}-${index}`} className="flex gap-2 py-0.5">
                    <span className="w-14 text-slate-400">{event.time_seconds}s</span>
                    <Chip tone={event.event === "disappeared" ? "warn" : "good"}>{event.event.replace(/_/g, " ")}</Chip>
                    <span>{event.label}</span>
                  </li>
                ))}
              </ul>
            )}
            {result.events_truncated ? <p className="text-xs text-slate-400">Events list cut pannitaen (limit).</p> : null}
          </Card>

          <Card title="Frames">
            <div className="max-h-64 overflow-auto">
              <table className="w-full text-left text-xs">
                <caption className="sr-only">Analysed frames</caption>
                <thead className="text-slate-400">
                  <tr>
                    <th scope="col" className="py-1 pr-3">Time</th>
                    <th scope="col" className="py-1 pr-3">Objects</th>
                    <th scope="col" className="py-1">Detect ms</th>
                  </tr>
                </thead>
                <tbody>
                  {result.frames.map((frame) => (
                    <tr key={frame.index} className="border-t border-slate-800">
                      <td className="py-1 pr-3">{frame.time_seconds}s</td>
                      <td className="py-1 pr-3">{countsText(frame.counts)}</td>
                      <td className="py-1">{frame.detect_ms.toFixed(0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          {result.peak_frame ? (
            <Card title={`Busiest frame (${result.peak_frame.time_seconds}s)`}>
              <SceneView scene={result.peak_frame.scene} />
            </Card>
          ) : null}

          <Card title="Timing">
            <p className="text-xs">
              Total {result.timing.total_ms.toFixed(0)} ms. First frame {result.frames[0]?.detect_ms.toFixed(0)} ms
              (model load serum).{" "}
              {steady !== null ? `Other frames average ${steady.toFixed(0)} ms.` : "Only one frame analysed."}
            </p>
            <LimitList items={result.limitations} />
          </Card>
        </div>
      ) : null}
    </div>
  );
}