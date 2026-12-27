import type { ELK, ElkNode } from 'elkjs/lib/elk-api';
import { nodeKinds, tones, wrap, type Architecture, type Block, type Kind, type Point, type Tone } from './architectureLayout.ts';

export type DiagramSpec = {
  nodes: { id: string; label: string; stage?: string; kind?: Kind | null; tone?: Tone }[];
  edges: { from: string; to: string }[];
};
export type Direction = 'LR' | 'TB';
export type Paper = 'single' | 'double';
export const maxNodes = 32, maxEdges = 64;
export const mmWidth = (paper?: Paper) => paper === 'single' ? 90 : 180;
export function validLabel(label: unknown, limit = 50): label is string {
  return typeof label === 'string' && !!label.trim() && label.length <= limit &&
    /^[\p{L}\p{N}\p{M} .:/()（）,+，·×±⊕⊗=、：_-]+$/u.test(label);
}

function check(condition: unknown): asserts condition {
  if (!condition) throw new Error('请核对模块名称与连接关系。仅支持 2–32 个模块和 1–64 条有效连线。');
}

// The drawing and every import use the same bounded schema. No free-form SVG, HTML or TeX.
export function blocksFor({ nodes, edges }: DiagramSpec): Block[] {
  check(Array.isArray(nodes) && nodes.length >= 2 && nodes.length <= maxNodes);
  check(Array.isArray(edges) && edges.length >= 1 && edges.length <= maxEdges);
  const ids = new Set(nodes.map(n => n.id));
  check(ids.size === nodes.length && new Set(edges.map(e => e.from + ':' + e.to)).size === edges.length);
  for (const { from, to } of edges) check(ids.has(from) && ids.has(to) && from !== to);
  return nodes.map(({ id, label, stage = '', kind, tone = 'auto' }) => {
    check(typeof id === 'string' && /^N\d{1,3}$/.test(id) && validLabel(label));
    check((stage === '' || validLabel(stage, 24)) && (kind == null || (typeof kind === 'string' && Object.hasOwn(nodeKinds, kind))));
    check(typeof tone === 'string' && Object.hasOwn(tones, tone));
    const incoming = edges.filter(e => e.to === id).length;
    const outgoing = edges.filter(e => e.from === id).length;
    const role = !incoming ? (outgoing ? 'input' : 'isolated') : !outgoing ? 'output' : incoming > 1 ? 'merge' : 'process';
    const glyph = kind === 'encoder' || kind === 'matrix' || kind === 'vector' || kind === 'attention' || kind === 'fusion';
    const lines = wrap(label, glyph ? 122 : 146);
    const length = Math.max(...lines.map(s => Array.from(s).reduce((n, c) =>
      n + (/[MW@]/.test(c) ? 15 : /[A-Z]/.test(c) ? 11 : /[ -~]/.test(c) ? 9 : 16), 0)));
    const ports = Math.max(incoming, outgoing) * 12 + 12;
    const width = Math.max(78, length + (glyph ? 59 : 26), ports);
    const height = Math.max(48, lines.length * 20 + 19, ports);
    return { id, label, stage, kind: kind ?? undefined, tone, lines, role, width, height, x: 0, y: 0 };
  });
}

export function diagramSpec(graph: Architecture): DiagramSpec {
  return { nodes: graph.nodes.map(({id,label,kind,stage,tone}) => ({id,label,kind,stage,tone})),
    edges: graph.edges.map(({from,to}) => ({from,to})) };
}

function stagePadding(nodes: Block[], direction: Direction) {
  const names = nodes.map(n => n.stage || '').filter(Boolean);
  if (!names.length) return { top: 20, left: 20 };
  return direction === 'LR' ? { top: 72, left: 20 } : { top: 20, left: 122 };
}

export { stageHeadings } from './architectureLayout.ts';

async function layered(spec: DiagramSpec, direction: Direction, paper: Paper, engine: ELK): Promise<Architecture> {
  const blocks = blocksFor(spec);
  const { top, left } = stagePadding(blocks, direction);
  const horizontal = direction === 'LR';
  const input: ElkNode = {
    id: 'root',
    layoutOptions: {
      'elk.algorithm': 'layered', 'elk.direction': horizontal ? 'RIGHT' : 'DOWN',
      'elk.edgeRouting': 'ORTHOGONAL', 'elk.spacing.nodeNode': '28',
      'elk.layered.spacing.nodeNodeBetweenLayers': horizontal ? '38' : '35',
      'elk.layered.spacing.edgeNodeBetweenLayers': '13',
      'elk.layered.spacing.edgeEdgeBetweenLayers': '12',
      'elk.spacing.edgeNode': '12', 'elk.layered.mergeEdges': 'false',
      'elk.padding': '[top=' + top + ',left=' + left + ',bottom=20,right=20]',
      'elk.layered.considerModelOrder.strategy': 'NODES_AND_EDGES',
      'elk.layered.cycleBreaking.strategy': 'DEPTH_FIRST',
      'elk.layered.nodePlacement.strategy': 'BRANDES_KOEPF',
      'elk.layered.nodePlacement.bk.fixedAlignment': 'BALANCED',
    },
    children: blocks.map(({id,width,height}) => ({ id, width, height })),
    edges: spec.edges.map(({from,to}, i) => ({ id: 'e' + i, sources: [from], targets: [to] })),
  };
  const layout = await engine.layout(input);
  const nodes = blocks.map(b => {
    const box = layout.children!.find(n => n.id === b.id)!;
    return { ...b, x: box.x! + b.width / 2, y: box.y! + b.height / 2 };
  });
  const edges = spec.edges.map(({from,to}, i) => {
    const path = layout.edges!.find(e => e.id === 'e' + i)?.sections?.[0];
    if (!path) throw new Error('连线布局失败，请检查模块的连接方向。');
    return { from, to, points: [path.startPoint, ...(path.bendPoints || []), path.endPoint].map(({x,y}) => ({ x: +x.toFixed(3), y: +y.toFixed(3) })) };
  });
  return { width: layout.width!, height: layout.height!, direction, paper, nodes, edges };
}

// Maximize printable label size subject to column width and a sensible figure height.
export async function arrange(spec: DiagramSpec, direction: Direction | 'auto', paper: Paper, engine: ELK) {
  if (direction !== 'auto') return layered(spec, direction, paper, engine);
  const lr = await layered(spec, 'LR', paper, engine);
  const tb = await layered(spec, 'TB', paper, engine);
  const cost = (g: Architecture) => Math.max(g.width / mmWidth(paper), g.height / (paper === 'single' ? 185 : 135));
  return cost(lr) <= cost(tb) * (paper === 'double' ? 1.32 : 1) ? lr : tb;
}

export function overlap(nodes: Block[]) {
  return nodes.some((a,i) => nodes.slice(i+1).some(b =>
    Math.abs(a.x-b.x) < (a.width+b.width)/2 + 5 && Math.abs(a.y-b.y) < (a.height+b.height)/2 + 5));
}

// Move only the touched node. Keep unaffected bends, ports and other manual placements.
export function moveBlock(g: Architecture, id: string, dx: number, dy: number): Architecture {
  const n = g.nodes.find(b => b.id === id)!;
  const pad = stagePadding(g.nodes, g.direction || 'TB');
  const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
  const x = clamp(n.x + Math.round(dx), n.width/2 + pad.left, Math.min(19000, g.width + 120));
  const y = clamp(n.y + Math.round(dy), n.height/2 + pad.top, Math.min(19000, g.height + 120));
  const nodes = g.nodes.map(b => b.id === id ? { ...b, x, y } : b);
  const edges = g.edges.map(e => {
    if (e.from !== id && e.to !== id) return e;
    const reverse = e.to === id;
    const pts = reverse ? e.points.slice().reverse() : e.points.slice();
    const [a,b] = pts;
    const next = { x: a.x + x - n.x, y: a.y + y - n.y };
    const horizontal = Math.abs(a.x - n.x) >= n.width / 2 - .01;
    if (pts.length === 2) {
      const mid = horizontal ? (next.x+b.x)/2 : (next.y+b.y)/2;
      pts.splice(1,0,...(horizontal ? [{x:mid,y:next.y},{x:mid,y:b.y}] : [{x:next.x,y:mid},{x:b.x,y:mid}]));
    } else pts[1] = horizontal ? { x:b.x, y:next.y } : { x:next.x, y:b.y };
    pts[0] = next;
    return { ...e, points: reverse ? pts.reverse() : pts };
  });
  return { ...g, width: Math.max(g.width, x+n.width/2+20), height: Math.max(g.height, y+n.height/2+20), nodes, edges };
}

// A dragged bend must not cut through a block, even when the boxes do not overlap.
export function crossesBlock(graph: Architecture) {
  return graph.edges.some(({points}) => points.slice(1).some((p,i) => {
    const a = points[i];
    return graph.nodes.some(n =>
      Math.max(p.x,a.x) > n.x-n.width/2+.01 && Math.min(p.x,a.x) < n.x+n.width/2-.01 &&
      Math.max(p.y,a.y) > n.y-n.height/2+.01 && Math.min(p.y,a.y) < n.y+n.height/2-.01);
  }));
}

// Metadata is a Mermaid comment. Other readers still get a usable, plain flowchart.
export function mermaidSource(graph: Architecture, includeLayout = false) {
  const parts = ['flowchart ' + (graph.direction === 'LR' ? 'LR' : 'TD'),
    ...graph.nodes.map(n => '    ' + n.id + '["' + n.label + '"]'),
    ...graph.edges.map(e => '    ' + e.from + ' --> ' + e.to)];
  if (includeLayout && graph.direction) {
    const meta = {
      size: [graph.width, graph.height], paper: graph.paper,
      boxes: graph.nodes.map(n => [n.id, n.x, n.y, n.kind || null, n.stage || '', n.tone || 'auto']),
      paths: graph.edges.map(e => [e.from, e.to, e.points.flatMap(p => [p.x, p.y])]),
    };
    parts.push('    %% nexus-v1 ' + JSON.stringify(meta));
  }
  return parts.join('\n');
}

export function restoreDiagram(lines: string[], direction: Direction): Architecture {
  const data = JSON.parse(lines.at(-1)!.slice('%% nexus-v1 '.length));
  const [width,height] = data.size;
  const paper = data.paper;
  check((paper === 'single' || paper === 'double') && [width,height].every(v => Number.isFinite(v) && v >= 30 && v <= 20000));
  const inside = (x: number, y: number) => Number.isFinite(x) && Number.isFinite(y) && x>=0 && y>=0 && x<=width && y<=height;
  const spec: DiagramSpec = { nodes: [], edges: [] };
  for (const line of lines.slice(0,-1)) {
    const node = /^(N\d{1,3})\["([^"]+)"\]$/.exec(line);
    if (node) {
      const [id,x,y,kind,stage,tone] = data.boxes[spec.nodes.length];
      check(node[1] === id && inside(x,y));
      spec.nodes.push({id, label: node[2], kind, stage, tone});
    } else {
      const m = /^(N\d{1,3}) --> (N\d{1,3})$/.exec(line);
      check(m);
      spec.edges.push({from:m[1], to:m[2]});
    }
  }
  const nodes = blocksFor(spec).map((node,i) => ({ ...node, x: Number(data.boxes[i][1]), y: Number(data.boxes[i][2]) }));
  check(nodes.length === data.boxes.length && data.paths.length === spec.edges.length);
  check(!overlap(nodes) && nodes.every(n => inside(n.x-n.width/2,n.y-n.height/2) && inside(n.x+n.width/2,n.y+n.height/2)));
  // ELK rounds path coordinates to .001. The first and last points must
  // actually touch their declared boxes, even when IDs still match the text.
  const onPort = (id: string, p: Point) => {
    const n = nodes.find(n => n.id === id)!;
    const dx = Math.abs(n.x-p.x) - n.width/2, dy = Math.abs(n.y-p.y) - n.height/2;
    return Math.abs(Math.max(dx, dy)) <= .01;
  };
  const edges = spec.edges.map(({from,to},i) => {
    const [a,b,coords] = data.paths[i];
    check(a===from && b===to && Array.isArray(coords) && coords.length>=4 && coords.length<=512 && coords.length%2===0);
    const points: Point[] = [];
    for (let j=0;j<coords.length;j+=2) {
      check(inside(coords[j],coords[j+1]));
      points.push({ x:coords[j], y:coords[j+1] });
    }
    check(onPort(from, points[0]) && onPort(to, points[points.length-1]));
    check(points.every((p,j) => !j || p.x === points[j-1].x || p.y === points[j-1].y));
    return {from,to,points};
  });
  const graph = { width, height, paper, direction, nodes, edges };
  check(!crossesBlock(graph));
  return graph;
}
