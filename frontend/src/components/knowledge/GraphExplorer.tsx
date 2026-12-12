"use client";

import { useEffect, useState, type FormEvent } from "react";
import { HEIGHT, WIDTH, layout } from "@/lib/graphLayout";
import {
  displayName,
  fetchGraph,
  searchEntities,
  type Entity,
  type GraphView,
} from "@/lib/knowledgeApi";
import { ApiError } from "@/lib/api";
import { Section, button, field } from "./ui";

// Above this many lines the labels only make the picture unreadable
const MAX_LABELS = 30;

const short = (text: string, max: number) =>
  text.length > max ? `${text.slice(0, max - 1)}…` : text;

interface Props {
  token: string;
  entityId: number | null;
  version: number;
  onSelect: (id: number | null) => void;
  onError: (err: unknown) => void;
}

export default function GraphExplorer({ token, entityId, version, onSelect, onError }: Props) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<Entity[] | null>(null);
  const [depth, setDepth] = useState(1);
  const [graph, setGraph] = useState<GraphView | null>(null);

  // Start at "You" when nothing is selected yet
  useEffect(() => {
    if (entityId !== null) return;
    let cancelled = false;
    searchEntities(token, "user")
      .then(({ items }) => {
        const self = items.find((item) => item.name === "user");
        if (!cancelled && self) onSelect(self.id);
      })
      .catch((err: unknown) => {
        if (!cancelled) onError(err);
      });
    return () => {
      cancelled = true;
    };
  }, [token, entityId, version, onSelect, onError]);

  useEffect(() => {
    if (entityId === null) return;
    let cancelled = false;
    fetchGraph(token, entityId, depth)
      .then((data) => {
        if (!cancelled) setGraph(data);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        // The entity went away with its last fact
        if (err instanceof ApiError && err.status === 404) onSelect(null);
        else onError(err);
      });
    return () => {
      cancelled = true;
    };
  }, [token, entityId, depth, version, onSelect, onError]);

  function onSearch(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const text = query.trim();
    if (!text) return;
    searchEntities(token, text)
      .then(({ items }) => setResults(items))
      .catch(onError);
  }

  const shown = graph && graph.center.id === entityId ? graph : null;
  const drawing = shown ? layout(shown) : null;

  return (
    <Section title="Graph explorer (approved facts mattum)">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <form onSubmit={onSearch} className="flex gap-2">
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            maxLength={100}
            placeholder="Name search pannu..."
            aria-label="Search entities"
            className={field}
          />
          <button type="submit" className={button} disabled={!query.trim()}>
            Search
          </button>
        </form>
        <label className="flex items-center gap-2 text-sm text-slate-300">
          Depth
          <select
            value={depth}
            onChange={(e) => setDepth(Number(e.target.value))}
            className={field}
          >
            <option value={1}>1</option>
            <option value={2}>2</option>
          </select>
        </label>
      </div>

      {results && (
        <div className="mb-3 flex flex-wrap items-center gap-2">
          {results.length === 0 && <span className="text-sm text-slate-400">Match illa.</span>}
          {results.map((item) => (
            <button
              key={item.id}
              className={button}
              onClick={() => {
                onSelect(item.id);
                setResults(null);
              }}
            >
              {displayName(item.name)}{" "}
              <span className="text-xs text-slate-500">{item.type}</span>
            </button>
          ))}
        </div>
      )}

      {entityId === null ? (
        <p className="text-sm text-slate-400">
          Name search pannu. Graph kaali-na, mudhalla facts extract panni approve pannu.
        </p>
      ) : !shown || !drawing ? (
        <p className="text-sm text-slate-400">Load aagudhu...</p>
      ) : (
        <>
          <svg
            viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
            role="group"
            aria-label={`Graph around ${displayName(shown.center.name)}`}
            className="w-full rounded-xl border border-slate-800 bg-slate-950"
          >
            <defs>
              <marker
                id="kg-arrow"
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="7"
                markerHeight="7"
                orient="auto"
              >
                <path d="M0 0L10 5L0 10z" className="fill-slate-500" />
              </marker>
            </defs>

            {drawing.links.map((link) => {
              const a = drawing.points.get(link.from);
              const b = drawing.points.get(link.to);
              if (!a || !b) return null;
              const length = Math.hypot(b.x - a.x, b.y - a.y) || 1;
              // Stop the line at the edge of the circle, so the arrow is visible
              const gap = 20 / length;
              return (
                <line
                  key={link.key}
                  x1={a.x + (b.x - a.x) * gap}
                  y1={a.y + (b.y - a.y) * gap}
                  x2={b.x - (b.x - a.x) * gap}
                  y2={b.y - (b.y - a.y) * gap}
                  markerEnd="url(#kg-arrow)"
                  className="stroke-slate-600"
                />
              );
            })}

            {drawing.links.length <= MAX_LABELS &&
              drawing.links.map((link) => {
                const a = drawing.points.get(link.from);
                const b = drawing.points.get(link.to);
                if (!a || !b) return null;
                // Nearer to the outer node, where there is more room
                const t = link.from === shown.center.id ? 0.55 : 0.45;
                return (
                  <text
                    key={link.key}
                    x={a.x + (b.x - a.x) * t}
                    y={a.y + (b.y - a.y) * t - 4}
                    textAnchor="middle"
                    className="fill-slate-400 text-[11px]"
                  >
                    {short(link.label, 28)}
                  </text>
                );
              })}

            {shown.nodes.map((node) => {
              const p = drawing.points.get(node.id);
              if (!p) return null;
              const isCenter = node.id === shown.center.id;
              return (
                <g
                  key={node.id}
                  role="button"
                  tabIndex={0}
                  onClick={() => onSelect(node.id)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onSelect(node.id);
                    }
                  }}
                  className="cursor-pointer"
                >
                  <title>{`${displayName(node.name)} (${node.type})`}</title>
                  <circle
                    cx={p.x}
                    cy={p.y}
                    r={isCenter ? 20 : 16}
                    className={
                      isCenter
                        ? "fill-indigo-600 stroke-indigo-300"
                        : "fill-slate-800 stroke-slate-500"
                    }
                  />
                  <text
                    x={p.x}
                    y={p.y + 34}
                    textAnchor="middle"
                    className="fill-slate-100 text-[13px]"
                  >
                    {short(displayName(node.name), 22)}
                  </text>
                </g>
              );
            })}
          </svg>

          {shown.truncated && (
            <p className="mt-2 text-xs text-amber-300">
              Facts romba adhigam: mudhal 100 mattum kaatturom.
            </p>
          )}
          {shown.edges.length === 0 ? (
            <p className="mt-2 text-sm text-slate-400">
              Indha entity-ku approved fact illa. Keezha pending facts-a approve pannunga.
            </p>
          ) : (
            <details className="mt-2 text-xs text-slate-300">
              <summary className="cursor-pointer text-slate-400">
                List-a paaru ({shown.edges.length})
              </summary>
              <ul className="mt-1 space-y-1">
                {shown.edges.map((edge) => (
                  <li key={edge.id}>
                    {displayName(edge.subject)}{" "}
                    <span className="text-slate-500">{edge.predicate}</span>{" "}
                    {displayName(edge.object)}
                  </li>
                ))}
              </ul>
            </details>
          )}
        </>
      )}
    </Section>
  );
}