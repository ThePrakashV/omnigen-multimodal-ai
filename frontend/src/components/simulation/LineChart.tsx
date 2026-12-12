// Phase 35D: a small SVG line chart, no chart library

export default function LineChart({ label, points }: { label: string; points: number[] }) {
  if (points.length === 0) return null;
  const low = Math.min(...points);
  const high = Math.max(...points);
  const span = high - low || 1;
  const step = points.length > 1 ? 600 / (points.length - 1) : 0;
  const line = points
    .map((p, i) => `${(i * step).toFixed(1)},${(150 - ((p - low) / span) * 140).toFixed(1)}`)
    .join(" ");

  return (
    <figure className="rounded-xl border border-slate-800 p-3">
      <figcaption className="mb-2 text-xs text-slate-400">
        {label} (simulated). Lowest {low}, highest {high}.
      </figcaption>
      <svg viewBox="0 0 600 160" role="img" aria-label={label} className="w-full">
        <polyline points={line} fill="none" stroke="#818cf8" strokeWidth="2" />
      </svg>
    </figure>
  );
}