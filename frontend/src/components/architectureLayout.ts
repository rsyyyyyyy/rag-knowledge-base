import dagre from '@dagrejs/dagre';

export type Point = { x: number; y: number };
export const nodeKinds = { input: '输入', process: '处理', encoder: '编码器', matrix: '矩阵', vector: '向量', attention: '注意力', fusion: '融合', output: '输出' };
export type Kind = keyof typeof nodeKinds;
export const tones = { auto: '自动配色', blue: '靛蓝', green: '青绿', amber: '琥珀', violet: '紫色', gray: '灰度' };
export type Tone = keyof typeof tones;
export type Block = Point & {
  stage?: string; kind?: Kind; tone?: Tone;
  id: string; label: string; lines: string[]; width: number; height: number;
  role: 'input' | 'output' | 'merge' | 'process' | 'isolated';
};
export type Route = { from: string; to: string; points: Point[] };
export type Architecture = { direction?: 'LR' | 'TB'; paper?: 'single' | 'double'; nodes: Block[]; edges: Route[]; width: number; height: number };

const blockWidth = 176;
const lineHeight = 21;

// Split CJK freely, but keep short English terms and model names together.
export function wrap(label: string, limit = blockWidth - 22) {
  const lines: string[] = [];
  let line = '';
  const width = (text: string) => Array.from(text).reduce((n, c) =>
    n + (/[MW@]/.test(c) ? 15 : /[A-Z]/.test(c) ? 11 : /[ -~]/.test(c) ? 9 : 16), 0);
  for (const token of label.match(/[a-zA-Z0-9_.-]+|./gu) ?? []) {
    for (const part of width(token) > limit ? Array.from(token) : [token]) {
      if (line && width(line + part) > limit) {
        lines.push(line.trimEnd());
        line = '';
      }
      line += line ? part : part.trimStart();
    }
  }
  if (line) lines.push(line);
  return lines;
}

// Only read the two bounded grammars emitted by the writing API. Never execute source.
export function layoutArchitecture(code: string): Architecture {
  const labels = new Map<string, string>();
  const links = new Map<string, [string, string]>();
  for (const line of code.split('\n')) {
    const node = /^\s*(N\d+)\["([^"]+)"\]/.exec(line) ?? /^\\node.*?\((N\d+)\) \{([^}]+)\}/.exec(line);
    const edge = /^\s*(N\d+) --> (N\d+)/.exec(line) ?? /^\\draw.*?\((N\d+)\) to\[.*?\] \((N\d+)\)/.exec(line);
    if (node) labels.set(node[1], node[2].replace(/\\_/g, '_'));
    if (edge) links.set(edge[1] + ':' + edge[2], [edge[1], edge[2]]);
  }
  if (labels.size < 2 || labels.size > 32 || !links.size || links.size > 64 ||
      [...links.values()].some(([a,b]) => a === b || !labels.has(a) || !labels.has(b))) {
    throw new Error('架构图的模块或连线不完整，请检查描述后重新生成。');
  }
  const g = new dagre.graphlib.Graph().setGraph({
    rankdir: 'TB', nodesep: 40, ranksep: 42, edgesep: 24, marginx: 26, marginy: 24,
  });
  for (const [id, label] of labels) {
    const lines = wrap(label);
    g.setNode(id, { width: blockWidth, height: 23 + lines.length * lineHeight, lines });
  }
  for (const [a, b] of links.values()) g.setEdge(a, b, {});
  dagre.layout(g);
  const { width, height }: { width: number; height: number } = g.graph();
  // Mirroring the entire layout preserves crossings and puts the first input on the left.
  const inputs = g.sources().filter(id => g.outEdges(id)?.length);
  const mirror = inputs.length > 1 && g.node(inputs[0]).x > g.node(inputs[inputs.length - 1]).x;
  const project = ({ x, y }: Point) => ({ x: mirror ? width - x : x, y });
  const nodes = [...labels].map(([id,label]): Block => {
    const node = g.node(id);
    const incoming = g.inEdges(id)?.length ?? 0;
    const outgoing = g.outEdges(id)?.length ?? 0;
    const role = !incoming ? (outgoing ? 'input' : 'isolated')
      : !outgoing ? 'output' : incoming > 1 ? 'merge' : 'process';
    return { id, label, ...project(node), width: node.width, height: node.height, lines: node.lines, role };
  });
  const edges: Route[] = g.edges().map(e => ({
    from: e.v, to: e.w, points: g.edge(e).points.map(project),
  }));
  // Use separate ports for each branch. Keep Dagre's intermediate waypoints for
  // skip connections and feedback loops so they pass around intervening nodes.
  for (const node of nodes) {
    const sides = new Map<number, { end: Point; next: Point }[]>();
    for (const { from, to, points } of edges) {
      if (from !== node.id && to !== node.id) continue;
      const outgoing = from === node.id;
      const end = points[outgoing ? 0 : points.length - 1];
      const next = points[outgoing ? 1 : points.length - 2];
      const side = Math.sign(next.y - node.y);
      const ports = sides.get(side) ?? [];
      ports.push({ end, next });
      sides.set(side, ports);
    }
    for (const [side, ports] of sides) {
      ports.sort((a,b) => a.next.x - b.next.x);
      ports.forEach(({ end }, i) => {
        end.x = node.x + ((i + 1) / (ports.length + 1) - .5) * (node.width - 16);
        end.y = node.y + side * (node.height / 2 + 1);
      });
    }
  }
  return { width, height, nodes, edges };
}

export function edgePath(points: Point[], tex = false) {
  const coord = ({ x, y }: Point) => tex ? '(' + x + ',' + (-y) + ')' : x + ' ' + y;
  const start = points[0];
  let path = (tex ? '' : 'M') + coord(start);
  // Adjacent ranks only need a single curve. Longer links follow the empty lanes.
  const route = points.length === 3 ? [start, points[2]] : points;
  for (let i = 1; i < route.length; i++) {
    const a = route[i - 1], b = route[i];
    const mid = (a.y + b.y) / 2;
    const c1 = coord({x: a.x, y: mid}), c2 = coord({x: b.x, y: mid});
    path += tex ? ' .. controls ' + c1 + ' and ' + c2 + ' .. ' + coord(b)
      : ' C' + c1 + ' ' + c2 + ' ' + coord(b);
  }
  return path;
}

export function stageHeadings(graph: Architecture) {
  const horizontal = graph.direction === 'LR';
  const begin = (n: Block) => horizontal ? n.x - n.width / 2 : n.y - n.height / 2;
  const end = (n: Block) => horizontal ? n.x + n.width / 2 : n.y + n.height / 2;
  const bands: {start: number; end: number; names: string[]}[] = [];
  for (const n of [...graph.nodes].sort((a,b) => begin(a) - begin(b))) {
    const last = bands.at(-1);
    const name = n.stage || '';
    if (last && (begin(n) < last.end || (last.names.length === 1 && last.names[0] === name))) {
      last.end = Math.max(last.end, end(n));
      if (name && !last.names.includes(name)) last.names.push(name);
    } else bands.push({ start: begin(n), end: end(n), names: name ? [name] : [] });
  }
  return bands.filter(b => b.names.length).map(b => {
    const title = b.names.join(' / ');
    const lines = wrap(title, horizontal ? b.end - b.start + 12 : 92);
    const capacity = horizontal ? 3 : Math.max(2, Math.floor((b.end - b.start + 12) / 18));
    if (lines.length > capacity) {
      lines.length = capacity;
      lines[capacity - 1] = lines[capacity - 1].slice(0, -1) + '…';
    }
    return { ...b, title, lines };
  });
}

const palette = {
  blue: ['#eff5fc','#3d648f'], green: ['#e9f7f3','#22736a'], amber: ['#fff4e6','#ab6223'],
  violet: ['#f6f1ff','#725399'], gray: ['#f2f4f7','#556579'],
};
export function colors(n: Block) {
  const tone: Tone = n.tone || 'auto';
  if (tone !== 'auto') return palette[tone];
  if (n.role === 'isolated') return palette.amber;
  if (n.kind === 'attention') return palette.green;
  if (n.kind === 'fusion' || n.role === 'merge') return palette.amber;
  if (n.kind === 'output' || n.role === 'output') return palette.green;
  if (n.kind === 'input' || n.role === 'input') return ['#ffffff','#69829c'];
  return palette.blue;
}
// Share actual geometry with the exported LaTeX instead of stacking nodes by index.
export function tikzPicture(graph: Architecture) {
  const { nodes, edges, direction } = graph;
  const safe = (s: string) => s.replace(/[^\p{L}\p{N}\p{M} .:/()（）,+，·×±⊕⊗=、：_-]/gu, ' ').replaceAll('_', '\\_');
  const source = [
    '\\begin{tikzpicture}[x=.72pt,y=.72pt,box/.style={draw=blue!65!black,',
    'rounded corners=4pt,fill=blue!4,align=center,inner sep=1pt,font=\\small}]',
  ];
  if (direction) for (const {start,end,lines} of stageHeadings(graph)) {
    const lr = direction === 'LR', mid = (start+end)/2;
    const pos = lr ? '('+mid+',-32)' : '(54,'+(-mid)+')';
    const rule = lr ? '('+start+',-61) -- ('+end+',-61)' : '(108,'+(-start)+') -- (108,'+(-end)+')';
    source.push('\\node[align=center,font=\\small\\bfseries] at '+pos+' {'+lines.map(safe).join('\\\\')+'};',
      '\\draw[gray!60] '+rule+';');
  }
  for (const node of nodes) {
    const {id,x,y,width,height,lines}=node;
    const label = lines.map(safe).join('\\\\');
    if (direction) {
      const [fill,stroke]=colors(node);
      source.push('\\definecolor{nmfill}{HTML}{'+fill.slice(1)+'}', '\\definecolor{nmline}{HTML}{'+stroke.slice(1)+'}');
    }
    const style = direction ? 'fill=nmfill,draw=nmline,' : '';
    source.push('\\node[box,' + style + 'minimum width=' + width * .72 + 'pt,minimum height=' + height * .72 +
      'pt] (' + id + ') at (' + x + ',' + (-y) + ') {' + label + '};');
  }
  for (const edge of edges) {
    const path = direction ? edge.points.map(p => '(' + p.x + ',' + (-p.y) + ')').join(' -- ') : edgePath(edge.points, true);
    source.push('\\draw[->,thick,blue!55!black] ' + path + ';');
  }
  return [...source, '\\end{tikzpicture}'].join('\n');
}

export function tikzSource(graph: Architecture) {
  return [
    '% Compile with XeLaTeX', '\\documentclass[tikz,border=6pt]{standalone}',
    ...(graph.nodes.some(n => /[\u3400-\u9fff]/u.test(n.label + (n.stage || ''))) ? ['\\usepackage{ctex}'] : []),
    '\\begin{document}', tikzPicture(graph), '\\end{document}',
  ].join('\n');
}
