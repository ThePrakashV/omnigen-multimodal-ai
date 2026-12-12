import type { GraphView } from "./knowledgeApi";

// Phase 32E: a small radial layout, so no graph package is needed.
// The centre entity is in the middle, direct neighbours on the first ring, the rest outside.

export const WIDTH = 800;
export const HEIGHT = 560;

export interface Point {
  x: number;
  y: number;
}

export interface Link {
  key: string;
  from: number;
  to: number;
  label: string;
}

function onCircle(angle: number, radiusX: number, radiusY: number): Point {
  return {
    x: WIDTH / 2 + radiusX * Math.cos(angle),
    y: HEIGHT / 2 + radiusY * Math.sin(angle),
  };
}

export function layout(graph: GraphView): { points: Map<number, Point>; links: Link[] } {
  // The API gives fact edges by name; entity names are unique for one user
  const idOf = new Map(graph.nodes.map((n) => [n.name, n.id]));
  const links = new Map<string, Link>();
  for (const edge of graph.edges) {
    const from = idOf.get(edge.subject);
    const to = idOf.get(edge.object);
    if (from === undefined || to === undefined) continue;
    const key = `${from}-${to}`;
    const known = links.get(key);
    if (known) known.label += `, ${edge.predicate}`;
    else links.set(key, { key, from, to, label: edge.predicate });
  }

  const center = graph.center.id;
  const inner = new Set<number>();
  for (const link of links.values()) {
    if (link.from === center) inner.add(link.to);
    if (link.to === center) inner.add(link.from);
  }
  inner.delete(center);

  const points = new Map<number, Point>([[center, { x: WIDTH / 2, y: HEIGHT / 2 }]]);
  const outer = graph.nodes.map((n) => n.id).filter((id) => id !== center && !inner.has(id));
  const angles = new Map<number, number>();
  const innerIds = [...inner];
  innerIds.forEach((id, i) => {
    // Two neighbours go left and right: above and below, the labels would overlap
    const start = innerIds.length === 2 ? Math.PI : -Math.PI / 2;
    const angle = (2 * Math.PI * i) / innerIds.length + start;
    angles.set(id, angle);
    // With an outer ring the inner ring has to be smaller
    points.set(
      id,
      outer.length ? onCircle(angle, 190, 135) : onCircle(angle, 280, 200),
    );
  });

  // Outer nodes keep the order of their parents, so fewer lines cross
  const parentAngle = (id: number) => {
    for (const link of links.values()) {
      const other = link.from === id ? link.to : link.to === id ? link.from : null;
      if (other !== null && angles.has(other)) return angles.get(other)!;
    }
    return 0;
  };
  outer.sort((a, b) => parentAngle(a) - parentAngle(b));
  outer.forEach((id, i) => {
    const angle = (2 * Math.PI * (i + 0.5)) / outer.length - Math.PI / 2;
    points.set(id, onCircle(angle, 340, 232));
  });

  return { points, links: [...links.values()] };
}