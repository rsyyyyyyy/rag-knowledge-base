import type { Link, Node } from './graphModel';

type Chip = { link: Link; label: string; x: number; y: number; w: number };
export type MethodBundle = {
  paperId: string; used: Link[]; baselines: Link[]; chips: Chip[];
  open: boolean; baselineY: number;
};
export type GraphVertex = Node & {
  x: number; y: number; w: number; h: number; text: string; second?: string;
  bundle?: MethodBundle;
};

// Each occurrence keeps its real edge id (for evidence) and target id (for
// shared highlights). The container is local to the canvas, never a new fact.
function bundleVertex(paper: GraphVertex, links: Link[], byId: Map<string, GraphVertex>,
  w: number, expanded: boolean): GraphVertex {
  const used = links.filter(link => link.kind !== 'compares')
    .sort((a, b) => Number(!!b.method_role) - Number(!!a.method_role));
  const baselines = links.filter(link => link.kind === 'compares');
  const open = !used.length || expanded;
  const chips: Chip[] = [];
  let y = 0;
  function pack(group: Link[]) {
    let x = 10;
    y += 30;
    for (const link of group) {
      const text = (link.method_role === 'proposed' ? '提出 · ' : '') + byId.get(link.target)!.label;
      let width = 18, label = '';
      for (const c of text) {
        const size = c.charCodeAt(0) > 255 ? 13 : /[MW]/.test(c) ? 11 : /[A-Z]/.test(c) ? 9 : 7;
        if (width + size > w - 20) {
          label = Array.from(label).slice(0, -2).join('') + '…';
          width = w - 20;
          break;
        }
        label += c; width += size;
      }
      if (x + width > w - 10) { x = 10; y += 28; }
      chips.push({ link, label, x, y, w: width });
      x += width + 6;
    }
    y += 25;
  }
  if (used.length) pack(used);
  const baselineY = y;
  if (open && baselines.length) pack(baselines);
  return { id: 'method-group:' + paper.id, kind: 'method', label: '技术方法', description: paper.label,
    x: 0, y: 0, w, h: y + 8, text: '', bundle: { paperId: paper.id, used, baselines, open, baselineY, chips } };
}

export function layoutMethodRows(points: GraphVertex[], primary: Link[], width: number, height: number,
  expanded: ReadonlySet<string>): GraphVertex[] {
  const byId = new Map(points.map(p => [p.id, p]));
  const papers = points.filter(p => p.kind === 'paper');
  const concepts = points.filter(p => p.kind !== 'paper' && p.kind !== 'method');
  const methods = new Map<string, Link[]>();
  for (const e of primary) {
    if (e.kind === 'mentions' || byId.get(e.source)?.kind !== 'paper'
      || byId.get(e.target)?.kind !== 'method') continue;
    if (!methods.has(e.source)) methods.set(e.source, []);
    methods.get(e.source)!.push(e);
  }
  const boxWidth = width < 620 ? Math.max(192, Math.min(292, width - 254)) : Math.round(Math.min(325, width * .372));
  const boxes = new Map<string, GraphVertex>();
  for (const paper of papers) {
    const entries = methods.get(paper.id);
    if (entries) boxes.set(paper.id, bundleVertex(paper, entries, byId, boxWidth, expanded.has(paper.id)));
  }
  return layoutConceptRows([...papers, ...concepts], primary, width, height, boxes);
}

// Count inversions between the order of papers and the order of their
// neighbours on each side. Shared endpoints are fans, not crossings.
function reduceCrossings(papers: GraphVertex[], sides: GraphVertex[][], owners: Map<string, GraphVertex[]>) {
  if (papers.length < 3 || papers.length > 24) return;
  function count(order: GraphVertex[], limit: number) {
    order.forEach((p, i) => { p.y = i; });
    let cost = 0;
    for (const side of sides) {
      const groups = side.map(node => owners.get(node.id)!);
      const centres = groups.map(group => group.reduce((sum, p) => sum + p.y, 0) / Math.max(1, group.length));
      for (let j = 1; j < groups.length; j++) {
        for (let i = 0; i < j; i++) {
          if (groups[i].length === 1 && groups[j].length === 1) continue;
          const sign = centres[i] <= centres[j] ? 1 : -1;
          for (const a of groups[i]) for (const b of groups[j]) {
            if ((a.y - b.y) * sign > 0 && ++cost >= limit) return cost;
          }
        }
      }
    }
    return cost;
  }
  let best = count(papers, Infinity);
  // Bound the search so expanding a method group stays responsive.
  for (let pass = 0; pass < 2 && best; pass++) {
    const before = best;
    for (const paper of [...papers]) {
      const trial = papers.filter(p => p !== paper);
      for (let i = 0; i < papers.length && best; i++) {
        trial.splice(i, 0, paper);
        const cost = count(trial, best);
        if (cost < best) {
          papers.splice(0, papers.length, ...trial);
          best = cost;
        }
        trial.splice(i, 1);
      }
    }
    if (best === before) break;
  }
}

// Keep a single paper column even when the viewport is short. A second column
// would put a paper directly in the path from another paper to its question.
export function layoutConceptRows(points: GraphVertex[], links: Link[], width: number, height: number,
  boxes = new Map<string, GraphVertex>()) {
  const papers = points.filter(p => p.kind === 'paper');
  const concepts = points.filter(p => p.kind !== 'paper');
  if (!papers.length) return points;
  const hasQuestions = concepts.some(p => p.kind === 'problem');
  const left: GraphVertex[] = [], right: GraphVertex[] = [];
  for (const p of concepts) {
    const onRight = hasQuestions ? p.kind === 'problem' : ['dataset', 'metric'].includes(p.kind);
    (onRight && !boxes.size ? right : left).push(p);
  }
  const byId = new Map(points.map(p => [p.id, p]));
  const owners = new Map(concepts.map(p => [p.id, [] as GraphVertex[]]));
  for (const e of links) {
    const paper = byId.get(e.source);
    if (paper?.kind === 'paper' && e.kind !== 'mentions') owners.get(e.target)?.push(paper);
  }

  // When method cards occupy the right lane, keep a paper's own question
  // directly underneath it. Shared questions still need a separate lane.
  const below = new Map<GraphVertex, GraphVertex>();
  if (boxes.size) {
    for (const paper of papers) {
      const own = left.filter(n => n.kind === 'problem' && owners.get(n.id)!.length === 1
        && owners.get(n.id)![0] === paper);
      if (own.length === 1) {
        below.set(paper, own[0]);
        left.splice(left.indexOf(own[0]), 1);
      }
    }
  }

  // Order related papers together, then improve the order of small graphs.
  const sides = [left, right];
  const targets = new Map(papers.map(p => [p, [[], []] as GraphVertex[][]]));
  sides.forEach((side, i) => {
    for (const node of side) {
      const group = owners.get(node.id)!;
      for (const p of group) targets.get(p)![i].push(node);
      node.h = Math.max(node.h, portHeight(group.length));
    }
  });
  const mean = (group: GraphVertex[]) => group.reduce((n, p) => n + p.y, 0) / Math.max(group.length, 1);
  for (let pass = 0; pass < 4; pass++) {
    papers.forEach((p, i) => { p.y = i; });
    for (const node of concepts) node.y = mean(owners.get(node.id)!);
    const rank = new Map(papers.map(p => {
      const neighbours = targets.get(p)!.flat();
      return [p, neighbours.length ? mean(neighbours) : Infinity];
    }));
    papers.sort((a, b) => rank.get(a)! - rank.get(b)!);
  }
  reduceCrossings(papers, sides, owners);

  const maxW = (band: GraphVertex[]) => Math.max(0, ...band.map(p => p.w));
  const paperW = Math.max(maxW(papers), maxW([...below.values()]));
  const widths = [maxW(left), Math.max(maxW(right), maxW([...boxes.values()]))];
  const lanes = widths.filter(Boolean).length;
  const gap = Math.max(width < 620 ? 54 : 72, Math.min(320,
    (width - 58 - paperW - widths[0] - widths[1]) / Math.max(1, lanes)));
  const rowSizes = papers.map(p => {
    const counts = targets.get(p)!.map(side => side.length);
    p.h = Math.max(p.h, portHeight(Math.max(...counts)));
    p.w = paperW;
    const question = below.get(p);
    const stack = p.h + (question ? question.h + 20 : 0);
    return Math.max(stack, boxes.get(p.id)?.h ?? 0, ...targets.get(p)!.flat()
      .filter(n => owners.get(n.id)!.length === 1).map(n => n.h)) + (question ? 24 : 12);
  });
  const paperHeight = rowSizes.reduce((a, b) => a + b, 0);
  const span = Math.max(paperHeight, ...sides.map(side => side.reduce((n, p) => n + p.h + 12, 0)),
    Math.min(height - 16, papers.length * 116));
  const extra = (span - paperHeight) / papers.length;
  let y = -span / 2;
  papers.forEach((p, i) => {
    const row = rowSizes[i] + extra;
    const middle = y + row / 2;
    const question = below.get(p);
    p.x = 0; p.y = middle - (question ? (question.h + 20) / 2 : 0);
    if (question) {
      question.x = p.x;
      question.y = p.y + p.h / 2 + 20 + question.h / 2;
    }
    const box = boxes.get(p.id);
    if (box) { box.x = paperW / 2 + gap + box.w / 2; box.y = middle; }
    y += row;
  });

  for (const side of sides) {
    for (const p of side) {
      p.y = mean(owners.get(p.id)!);
      p.x = (side === left ? -1 : 1) * (paperW / 2 + gap + p.w / 2);
    }
    side.sort((a, b) => a.y - b.y);
    let floor = -span / 2;
    for (const p of side) {
      p.y = Math.max(p.y, floor + p.h / 2 + 6);
      floor = p.y + p.h / 2 + 6;
    }
    let ceiling = span / 2;
    for (let i = side.length - 1; i >= 0; i--) {
      const p = side[i];
      p.y = Math.min(p.y, ceiling - p.h / 2 - 6);
      ceiling = p.y - p.h / 2 - 6;
    }
  }
  return [...left, ...papers, ...below.values(), ...right, ...boxes.values()];
}

function portHeight(count: number) {
  return 18 + 10 * (Math.min(count, 10) - 1);
}
