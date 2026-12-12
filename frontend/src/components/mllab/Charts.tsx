"use client";

// Small chart pieces drawn with plain SVG and CSS (no chart library, no new npm package).

export function fmt(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "-";
  }
  return Number(value.toFixed(digits)).toString();
}

const PALETTE = [
  "#818cf8",
  "#34d399",
  "#fbbf24",
  "#fb7185",
  "#38bdf8",
  "#a78bfa",
  "#2dd4bf",
  "#fb923c",
  "#f472b6",
  "#a3e635",
];

export function clusterColor(cluster: number): string {
  return cluster < 0 ? "#64748b" : PALETTE[cluster % PALETTE.length];
}

export function MetricGrid({
  items,
}: {
  items: { label: string; value: string; hint?: string }[];
}) {
  return (
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
      {items.map((item) => (
        <div key={item.label} className="rounded-lg border border-slate-800 bg-slate-900 p-2">
          <div className="text-xs text-slate-400">{item.label}</div>
          <div className="text-lg font-semibold">{item.value}</div>
          {item.hint ? <div className="text-xs text-slate-500">{item.hint}</div> : null}
        </div>
      ))}
    </div>
  );
}

export function BarList({
  items,
  format = (v: number) => fmt(v),
}: {
  items: { label: string; value: number | null }[];
  format?: (value: number) => string;
}) {
  const top = Math.max(...items.map((item) => item.value ?? 0), 0);
  return (
    <ul className="flex flex-col gap-1">
      {items.map((item) => {
        const value = item.value ?? 0;
        const width = top > 0 ? Math.max((value / top) * 100, 1) : 0;
        return (
          <li key={item.label} className="flex items-center gap-2 text-xs">
            <span className="w-32 shrink-0 truncate text-slate-300" title={item.label}>
              {item.label}
            </span>
            <span className="h-3 flex-1 rounded bg-slate-800">
              <span
                className="block h-3 rounded bg-indigo-500"
                style={{ width: `${width}%` }}
              />
            </span>
            <span className="w-16 shrink-0 text-right text-slate-400">
              {item.value === null ? "-" : format(item.value)}
            </span>
          </li>
        );
      })}
    </ul>
  );
}

export function Histogram({
  counts,
  edges,
  label,
}: {
  counts: number[];
  edges: (number | null)[];
  label: string;
}) {
  const top = Math.max(...counts, 1);
  return (
    <figure aria-label={label}>
      <div className="flex h-24 items-end gap-0.5">
        {counts.map((count, index) => (
          <div
            key={index}
            className="flex-1 rounded-t bg-indigo-500"
            style={{ height: `${(count / top) * 100}%` }}
            title={`${fmt(edges[index], 2)} to ${fmt(edges[index + 1], 2)}: ${count}`}
          />
        ))}
      </div>
      <figcaption className="mt-1 flex justify-between text-xs text-slate-500">
        <span>{fmt(edges[0], 2)}</span>
        <span>{label}</span>
        <span>{fmt(edges[edges.length - 1], 2)}</span>
      </figcaption>
    </figure>
  );
}

export function ConfusionMatrix({
  labels,
  matrix,
}: {
  labels: string[];
  matrix: number[][];
}) {
  const top = Math.max(...matrix.flat(), 1);
  return (
    <div className="overflow-x-auto">
      <table className="text-xs">
        <caption className="pb-1 text-left text-slate-400">
          Rows = real class, columns = predicted class
        </caption>
        <thead>
          <tr>
            <th className="p-1" />
            {labels.map((label) => (
              <th key={label} className="p-1 font-normal text-slate-400">
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={labels[i]}>
              <th className="p-1 text-right font-normal text-slate-400">{labels[i]}</th>
              {row.map((value, j) => (
                <td
                  key={labels[j]}
                  className="h-9 w-12 text-center"
                  style={{
                    backgroundColor: `rgba(99, 102, 241, ${0.1 + (value / top) * 0.8})`,
                    outline: i === j ? "1px solid #a5b4fc" : undefined,
                  }}
                >
                  {value}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export interface ScatterPoint {
  x: number | null;
  y: number | null;
  color?: string;
}

export function Scatter({
  points,
  xLabel,
  yLabel,
  diagonal = false,
  label,
}: {
  points: ScatterPoint[];
  xLabel: string;
  yLabel: string;
  diagonal?: boolean;
  label: string;
}) {
  const valid = points.filter(
    (p): p is { x: number; y: number; color?: string } => p.x !== null && p.y !== null,
  );
  if (valid.length === 0) {
    return <p className="text-xs text-slate-500">No points to draw.</p>;
  }
  const xs = valid.map((p) => p.x);
  const ys = valid.map((p) => p.y);
  const low = Math.min(...xs, ...(diagonal ? ys : []));
  const high = Math.max(...xs, ...(diagonal ? ys : []));
  const xMin = diagonal ? low : Math.min(...xs);
  const xMax = diagonal ? high : Math.max(...xs);
  const yMin = diagonal ? low : Math.min(...ys);
  const yMax = diagonal ? high : Math.max(...ys);
  const width = 360;
  const height = 240;
  const pad = 28;
  const scaleX = (v: number) => pad + ((v - xMin) / (xMax - xMin || 1)) * (width - pad * 2);
  const scaleY = (v: number) => height - pad - ((v - yMin) / (yMax - yMin || 1)) * (height - pad * 2);

  return (
    <svg
      role="img"
      aria-label={label}
      viewBox={`0 0 ${width} ${height}`}
      className="w-full max-w-lg rounded-lg border border-slate-800 bg-slate-900"
    >
      <line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} stroke="#475569" />
      <line x1={pad} y1={pad} x2={pad} y2={height - pad} stroke="#475569" />
      {diagonal ? (
        <line
          x1={scaleX(xMin)}
          y1={scaleY(yMin)}
          x2={scaleX(xMax)}
          y2={scaleY(yMax)}
          stroke="#64748b"
          strokeDasharray="4 3"
        />
      ) : null}
      {valid.map((p, index) => (
        <circle
          key={index}
          cx={scaleX(p.x)}
          cy={scaleY(p.y)}
          r={3}
          fill={p.color ?? "#818cf8"}
          fillOpacity={0.8}
        />
      ))}
      <text x={width / 2} y={height - 6} textAnchor="middle" fontSize="10" fill="#94a3b8">
        {xLabel}
      </text>
      <text
        x={10}
        y={height / 2}
        textAnchor="middle"
        fontSize="10"
        fill="#94a3b8"
        transform={`rotate(-90 10 ${height / 2})`}
      >
        {yLabel}
      </text>
    </svg>
  );
}