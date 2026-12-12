"use client";

// Plain SVG line chart for the training curves (no chart library, no new npm package).
import { fmt } from "@/components/mllab/Charts";

export interface Series {
  label: string;
  color: string;
  values: number[];
}

const WIDTH = 320;
const HEIGHT = 150;
const PAD = { left: 40, right: 8, top: 8, bottom: 22 };

export function LineChart({
  series,
  title,
}: {
  series: Series[];
  title: string;
}) {
  const finite = series.flatMap((s) => s.values).filter((v) => Number.isFinite(v));
  const points = Math.max(0, ...series.map((s) => s.values.length));
  if (finite.length === 0 || points === 0) {
    return (
      <figure aria-label={title}>
        <figcaption className="mb-1 text-xs text-slate-400">{title}</figcaption>
        <p className="text-xs text-slate-500">No epoch has finished yet.</p>
      </figure>
    );
  }

  const low = Math.min(...finite);
  const high = Math.max(...finite);
  const span = high - low || 1;
  const innerWidth = WIDTH - PAD.left - PAD.right;
  const innerHeight = HEIGHT - PAD.top - PAD.bottom;
  const x = (index: number) =>
    PAD.left + (points <= 1 ? innerWidth / 2 : (index / (points - 1)) * innerWidth);
  const y = (value: number) => PAD.top + (1 - (value - low) / span) * innerHeight;

  return (
    <figure aria-label={title}>
      <figcaption className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
        <span>{title}</span>
        <span className="flex gap-3">
          {series.map((s) => (
            <span key={s.label} className="flex items-center gap-1">
              <span
                className="inline-block h-2 w-3 rounded-sm"
                style={{ backgroundColor: s.color }}
              />
              {s.label}
            </span>
          ))}
        </span>
      </figcaption>
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        role="img"
        aria-label={`${title}: ${series.map((s) => s.label).join(", ")} per epoch`}
        className="w-full rounded border border-slate-800 bg-slate-900"
      >
        <line x1={PAD.left} y1={PAD.top} x2={PAD.left} y2={HEIGHT - PAD.bottom} stroke="#334155" />
        <line
          x1={PAD.left}
          y1={HEIGHT - PAD.bottom}
          x2={WIDTH - PAD.right}
          y2={HEIGHT - PAD.bottom}
          stroke="#334155"
        />
        <text x={PAD.left - 4} y={PAD.top + 8} textAnchor="end" fontSize="9" fill="#94a3b8">
          {fmt(high, 3)}
        </text>
        <text x={PAD.left - 4} y={HEIGHT - PAD.bottom} textAnchor="end" fontSize="9" fill="#94a3b8">
          {fmt(low, 3)}
        </text>
        <text x={PAD.left} y={HEIGHT - 6} fontSize="9" fill="#94a3b8">
          epoch 1
        </text>
        <text x={WIDTH - PAD.right} y={HEIGHT - 6} textAnchor="end" fontSize="9" fill="#94a3b8">
          epoch {points}
        </text>
        {series.map((s) => {
          const drawn = s.values
            .map((value, index) => ({ value, index }))
            .filter((p) => Number.isFinite(p.value));
          return (
            <g key={s.label}>
              <polyline
                fill="none"
                stroke={s.color}
                strokeWidth="1.8"
                points={drawn.map((p) => `${x(p.index)},${y(p.value)}`).join(" ")}
              />
              {drawn.length === 1 ? (
                <circle cx={x(drawn[0].index)} cy={y(drawn[0].value)} r="3" fill={s.color} />
              ) : null}
            </g>
          );
        })}
      </svg>
    </figure>
  );
}