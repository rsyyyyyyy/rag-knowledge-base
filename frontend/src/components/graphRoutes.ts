import type { Link } from './graphModel';
import type { GraphVertex } from './methodLayout';

type Point = { x: number; y: number };
type End = { node: GraphVertex; other: GraphVertex; point: Point };

// Use one ordered set of ports per side. Matching the vertical order at
// both ends prevents branches of the same fan crossing or sharing a tip.
export function conceptRoutes(points: GraphVertex[], links: Link[]) {
  const byId = new Map(points.map(p => [p.id, p]));
  const ports = new Map<GraphVertex, [End[], End[]]>();
  const paths = new Map<string, { start: Point; end: Point }>();
  function port(node: GraphVertex, other: GraphVertex) {
    const right = other.x > node.x;
    const point = { x: node.x + (right ? 1 : -1) * (node.w / 2 + 2), y: node.y };
    if (!ports.has(node)) ports.set(node, [[], []]);
    ports.get(node)![right ? 1 : 0].push({ node, other, point });
    return point;
  }
  for (const link of links) {
    const a = byId.get(link.source), b = byId.get(link.target);
    if (!a || !b || a.kind !== 'paper' || b.kind === 'paper' || b.bundle) continue;
    // Manual dragging can put nodes on top of each other. Let the free-form
    // connector handle these and all paper-to-paper links.
    if (Math.abs(a.x - b.x) < (a.w + b.w) / 2 + 16) continue;
    paths.set(link.id, { start: port(a, b), end: port(b, a) });
  }
  for (const sides of ports.values()) for (const ends of sides) {
    ends.sort((a, b) => a.other.y - b.other.y);
    ends.forEach(({ node, point }, i) => {
      const step = Math.min(11, (node.h - 16) / Math.max(1, ends.length - 1));
      point.y += step * (i - (ends.length - 1) / 2);
    });
  }
  return paths;
}

// The control points share a common x, making the curve horizontal at each
// endpoint. Use the same curve for labels and hit-testing as for the stroke.
export function rowCurve(start: Point, end: Point) {
  const mid = (start.x + end.x) / 2;
  return {
    path: `M${start.x},${start.y} C${mid},${start.y} ${mid},${end.y} ${end.x},${end.y}`,
    angle: end.x > start.x ? 0 : 180,
    end,
    pointAt(t: number) {
      const u = 1 - t;
      return {
        x: u ** 3 * start.x + 3 * u * t * mid + t ** 3 * end.x,
        y: start.y * u * u * (1 + 2 * t) + end.y * t * t * (3 - 2 * t),
      };
    },
  };
}
