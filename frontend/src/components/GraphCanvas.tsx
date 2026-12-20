import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { PointerEvent as ReactPointerEvent } from 'react';
import type { Link, Node } from './graphModel';
import './graph-canvas.css';

export type CanvasNode = Node;
export type CanvasLink = Link;
type Props = {
  nodes: CanvasNode[]; links: CanvasLink[]; selectedId: string; highlightIds: string[];
  onSelect: (id: string) => void; onFocus: (id: string) => void;
};
type Point = { x: number; y: number };
type View = Point & { scale: number };
type Vertex = CanvasNode & Point & { w: number; h: number; text: string; second?: string; sharedColumn?: boolean };
type Box = Point & { w: number; h: number };

const glyphs = {
  paper: 'M5 2h9l5 5v15H5ZM14 2v6h5M9 12h6m-6 4h4',
  dataset: 'M3 6a9 3.5 0 1 0 18 0a9 3.5 0 1 0 -18 0M3 6v12c0 5 18 5 18 0V6M3 12c0 5 18 5 18 0',
  topic: 'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  author: 'M7 7a5 5 0 1 0 10 0 5 5 0 1 0 -10 0M3 22c0-11 18-11 18 0',
  metric: 'M3 3v18h18M8 16v-5m5 5V6m5 10V9',
  method: 'M8 2h8v6H8ZM2 16h7v6H2Zm13 0h7v6h-7ZM12 8v4M5 16v-4h14v4',
  problem: 'M2 12a10 10 0 1 0 20 0 10 10 0 1 0 -20 0M9 9a3 3 0 1 1 4 3q-1 0-1 2m0 3v.1',
};
const origin: View = { x: 0, y: 0, scale: 1 };
const pairColors: Record<string, CanvasNode['kind']> = {
  shared: 'method', improves: 'method', compares: 'method', common: 'dataset',
  semantic: 'topic', topic: 'topic', related: 'topic', author: 'author', contrast: 'problem',
};
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
const distance = (v: Point, w: Point) => Math.hypot(w.x - v.x, w.y - v.y);
const between = (v: Point, w: Point, t: number) => ({ x: v.x + (w.x - v.x) * t, y: v.y + (w.y - v.y) * t });
const widthOf = (text: string, size: number) => Array.from(text).reduce((w, c) =>
  w + size * (/[A-Z%MW]/.test(c) ? .75 : /[il., :]/.test(c) ? .32 : c.charCodeAt(0) > 255 ? 1 : .59), 0);
function vertex(node: CanvasNode, compact: boolean): Vertex {
  const paper = node.kind === 'paper';
  if (compact) {
    const chars = Array.from(node.label);
    function line() {
      let result = '';
      while (chars.length && widthOf(result + chars[0], 12) <= 66) result += chars.shift();
      return result;
    }
    const text = line();
    let second = line();
    if (chars.length) second = second.slice(0, -1) + '…';
    return { ...node, x: 0, y: 0, text, second, w: 82, h: 40 };
  }
  const size = paper ? 14 : 13;
  const maxWidth = node.kind === 'dataset' ? 128 : 113;
  let text = '';
  for (const c of node.label) {
    if (widthOf(text + c, size) > maxWidth) { text += '…'; break; }
    text += c;
  }
  return { ...node, x: 0, y: 0, text, w: Math.max(88, widthOf(text, size) + 47), h: paper ? 44 : 38 };
}

// Anchor papers between the concepts they study and the resources they use.
// Sort each band by its neighbours' mean position to reduce crossings, keeping
// gaps large enough for labels. A repeated query produces the same layout.
function layout(nodes: CanvasNode[], links: CanvasLink[], width: number, height: number) {
  const compact = width < 505;
  const points = nodes.map(n => vertex(n, compact));
  const connected = new Map(points.map(p => [p.id, new Set<string>()]));
  for (const link of links) {
    connected.get(link.source)?.add(link.target);
    connected.get(link.target)?.add(link.source);
  }
  const papers = points.filter(p => p.kind === 'paper');
  // Place shared concepts between two papers so the two fans of edges do
  // not cross. Reserve the centre line for a direct paper-to-paper link.
  const concepts = points.filter(p => p.kind !== 'paper');
  if (papers.length === 2 && concepts.length >= 2 && concepts.length <= 15 &&
      concepts.every(item => connected.get(item.id)?.size === 2)) {
    const direct = connected.get(papers[0].id)?.has(papers[1].id);
    const offset = compact ? 196 : 288;
    papers[0].x = -offset;
    papers[1].x = offset;
    const gap = clamp((height - 76) / concepts.length, 48, 75);
    concepts.forEach((p, i) => {
      p.sharedColumn = true;
      const index = i - (concepts.length - 1) / 2;
      p.y = index * gap + (direct ? (index < 0 ? -1 : 1) * (concepts.length % 2 ? 40 : 16) : 0);
    });
    return points;
  }
  const left = points.filter(p => ['topic', 'problem', 'author'].includes(p.kind));
  const right = points.filter(p => ['method', 'dataset', 'metric'].includes(p.kind));
  const portrait = compact && width < height;
  const gap = portrait ? 96 : 90;
  const step = portrait ? 130 : compact ? 140 : 224;
  const cross = portrait ? width : height;
  const along = portrait ? height : width;
  // If there is only one type of concept, fan it out on both sides.
  const larger = left.length > right.length ? left : right;
  const smaller = larger === left ? right : left;
  if (!smaller.length && larger.length > 1) {
    smaller.push(...larger.splice(Math.ceil(larger.length / 2)));
  }
  const bands = [left, papers, right].filter(b => b.length);
  if (bands.length === 1) {
    if (points.length <= 8) {
      points.forEach((p, i) => {
        const angle = i * 2 * Math.PI / points.length + (points.length > 2 ? -Math.PI / 2 : 0);
        p.x = Math.cos(angle) * Math.max(compact ? 112 : 221, width * .33);
        p.y = Math.sin(angle) * Math.max(points.length < 8 ? 145 : 190, height * .34);
      });
    } else {
      const cols = Math.ceil(Math.sqrt(points.length * width / height * .55));
      points.forEach((p, i) => { p.x = (i % cols) * 214; p.y = Math.floor(i / cols) * 116; });
    }
    return points;
  }
  const order = new Map<string, number>();
  function sort(group: Vertex[]) {
    const positions = new Map(group.map(p => {
      const neighbour = [...connected.get(p.id)!].filter(id => order.has(id));
      const avg = neighbour.reduce((sum, id) => sum + order.get(id)!, 0) / neighbour.length;
      return [p.id, neighbour.length ? avg : 2];
    }));
    group.sort((a, b) => positions.get(a.id)! - positions.get(b.id)!);
    group.forEach((p, i) => order.set(p.id, (i + .5) / group.length));
  }
  sort(papers);
  for (let pass = 0; pass < 3; pass++) { sort(left); sort(right); sort(papers); }

  const maxRows = Math.max(6, Math.ceil(Math.sqrt(points.length * cross / along * step / gap)));
  const rows = Math.min(maxRows, Math.max(...bands.map(b => b.length)));
  const span = Math.max(gap * (rows - 1), Math.min(cross - 104, (rows - 1) * gap * 1.7));
  const separation = Math.max(step, (along - (portrait ? 112 : 236)) / (bands.length - 1));
  let axis = 0;
  for (const band of bands) {
    const cols = Math.ceil(band.length / maxRows);
    for (let j = 0; j < cols; j++) {
      const column = band.filter((_, index) => index % cols === j);
      column.forEach((p, i) => {
        const t = column.length === 1 ? .5 : i / (column.length - 1);
        const spread = column.length === 1 ? 0 : Math.max(gap * (column.length - 1),
          span * (column.length === rows ? 1 : .75));
        const drift = column.length === 1 ? 0 : Math.sin(i * 2.4 + bands.indexOf(band)) * (portrait ? 12 : clamp(width / 45, 8, 22));
        const u = axis + drift;
        const v = (t - .5) * spread;
        p.x = portrait ? v : u;
        p.y = portrait ? u : v;
      });
      axis += j + 1 < cols ? step : separation;
    }
  }
  return points;
}

function endPoint(node: Vertex, toward: Point) {
  const dx = toward.x - node.x, dy = toward.y - node.y;
  const f = Math.min((node.w / 2 + 2) / Math.abs(dx || .001), (node.h / 2 + 2) / Math.abs(dy || .001));
  return between(node, toward, f);
}

function edgesFor(points: Vertex[], links: CanvasLink[]) {
  const byId = new Map(points.map(p => [p.id, p]));
  const occupied: Box[] = [...points];
  const parallel = new Map<string, number>();
  return links.flatMap(link => {
    const a = byId.get(link.source), b = byId.get(link.target);
    if (!a || !b || a === b) return [];
    const key = [a.id, b.id].sort().join('|');
    const index = parallel.get(key) ?? 0;
    parallel.set(key, index + 1);
    const distanceAB = Math.max(1, distance(a, b));
    const dx = (b.x - a.x) / distanceAB, dy = (b.y - a.y) / distanceAB;
    // Route long same-band links around intervening papers.
    const sameBand = Math.abs(a.x - b.x) < 60 && distanceAB > 136
      && points.some(p => p !== a && p !== b && Math.abs(p.x - a.x) < p.w / 2
        && (p.y - a.y) * (p.y - b.y) < 0);
    const bend = (sameBand ? Math.min(255, distanceAB * .76) : 0)
      + (index ? Math.ceil(index / 2) * (index % 2 ? 70 : -70) * (a.id < b.id ? 1 : -1) : 0);
    const mid = between(a, b, .5);
    const fan = !bend && b.sharedColumn && Math.abs(a.x - b.x) >= 190;
    const control = fan ? { x: a.x + (b.x - a.x) * .22, y: b.y } : { x: mid.x - dy * bend, y: mid.y + dx * bend };
    const start = endPoint(a, control), end = endPoint(b, control);
    const path = 'M' + start.x + ',' + start.y + 'Q' + control.x + ',' + control.y + ' ' + end.x + ',' + end.y;
    const angle = Math.atan2(end.y - control.y, end.x - control.x) * 180 / Math.PI;
    const w = widthOf(link.label, 11) + 14;
    const positions = (fan ? [.7, .6, .5, .78] : [.5, .35, .65, .22, .78]).map(t =>
      between(between(start, control, t), between(control, end, t), t));
    const at = positions.find(p => !occupied.some(box =>
      Math.abs(p.x - box.x) < (w + box.w) / 2 + 4 && Math.abs(p.y - box.y) < box.h / 2 + 14));
    if (at) occupied.push({ ...at, w, h: 20 });
    return [{ ...link, a, b, path, end, angle, w, at: at ?? positions[0], fits: !!at }];
  });
}

function zoom(view: View, factor: number, x = 0, y = 0): View {
  const scale = clamp(view.scale * factor, .4, 10);
  return { scale, x: x + (view.x - x) * scale / view.scale, y: y + (view.y - y) * scale / view.scale };
}

export default function GraphCanvas(props: Props) {
  const root = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 760, height: 480 });
  useLayoutEffect(() => {
    const el = root.current;
    if (!el) return;
    const measure = () => {
      const width = el.clientWidth, height = el.clientHeight;
      if (width && height) setSize(v => width === v.width && height === v.height ? v : { width, height });
    };
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    measure();
    return () => observer.disconnect();
  }, []);
  // Keep manual positioning while selecting or inspecting, refit on scope changes.
  return <div className="gc-frame" ref={root}>
    {props.nodes.length
      ? <Scene key={[size.width, size.height, ...props.nodes.map(n => n.id), ...props.links.map(l => l.id)].join('|')}
          {...props} {...size} />
      : <p className="gc-empty">当前筛选范围没有节点，请调整筛选条件。</p>}
  </div>;
}

type Grab = {
  pointer: number; id?: string; start: Point; origin: Point; moved: boolean;
};

function Scene({ nodes, links, selectedId, highlightIds, onSelect, onFocus, width, height }:
  Props & { width: number; height: number }) {
  const canvas = useRef<SVGSVGElement>(null);
  const grab = useRef<Grab | null>(null);
  const [view, setView] = useState<View>(origin);
  const [offsets, setOffsets] = useState(new Map<string, Point>());
  const [hover, setHover] = useState('');
  const fullHeight = Math.max(120, height - 44);
  const initial = useMemo(() => layout(nodes, links, width, fullHeight), [nodes, links, width, fullHeight]);
  const points = useMemo(() => initial.map(p => ({ ...p, ...offsets.get(p.id) })), [initial, offsets]);
  const edges = useMemo(() => edgesFor(points, links), [points, links]);

  const left = Math.min(...initial.map(p => p.x - p.w / 2));
  const right = Math.max(...initial.map(p => p.x + p.w / 2));
  const top = Math.min(...initial.map(p => p.y - p.h / 2));
  const bottom = Math.max(...initial.map(p => p.y + p.h / 2));
  const fit = Math.max(.05, Math.min(1.18, (width - 44) / (right - left), (fullHeight - 30) / (bottom - top)));
  const scale = fit * view.scale;
  const cx = width / 2 + view.x - (left + right) * scale / 2;
  const cy = fullHeight / 2 + view.y - (top + bottom) * scale / 2;
  const visible = new Set([...points, ...edges].map(item => item.id));
  const active = hover || (visible.has(selectedId) ? selectedId : '');
  const lit = new Set(hover ? [] : highlightIds.filter(id => visible.has(id)));
  if (active && !lit.size) {
    lit.add(active);
    for (const e of edges) {
      if (e.id === active || e.source === active || e.target === active) {
        lit.add(e.id); lit.add(e.source); lit.add(e.target);
      }
    }
  } else {
    for (const e of edges) if (lit.has(e.id)) { lit.add(e.source); lit.add(e.target); }
  }
  const muted = (id: string) => lit.size > 0 && !lit.has(id) && id !== selectedId;
  const tip = points.find(p => p.id === hover);
  const linkTip = edges.find(e => e.id === hover);
  const marker = tip ?? linkTip?.at;
  const tooltipWidth = Math.min(width - 16, 254);
  const tooltipY = marker ? cy + marker.y * scale : 0;
  const reset = () => { setView(origin); setOffsets(new Map()); setHover(''); };

  useEffect(() => {
    const el = canvas.current;
    if (!el) return;
    function wheel(e: WheelEvent) {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      const rect = el!.getBoundingClientRect();
      const x = e.clientX - rect.left - width / 2, y = e.clientY - rect.top - fullHeight / 2;
      setView(v => zoom(v, Math.exp(-e.deltaY / 520), x, y));
      setHover('');
    }
    el.addEventListener('wheel', wheel, { passive: false });
    return () => el.removeEventListener('wheel', wheel);
  }, [width, fullHeight]);

  function down(e: ReactPointerEvent<SVGSVGElement>) {
    if (e.button || !e.isPrimary) return;
    const target = (e.target as Element).closest<SVGGElement>('[data-vertex]');
    const node = target && points.find(p => p.id === target.dataset.vertex);
    grab.current = {
      pointer: e.pointerId, id: node?.id, origin: node || view,
      start: { x: e.clientX, y: e.clientY }, moved: false,
    };
  }

  function move(e: ReactPointerEvent<SVGSVGElement>) {
    const g = grab.current;
    if (!g || g.pointer !== e.pointerId) return;
    const dx = e.clientX - g.start.x, dy = e.clientY - g.start.y;
    if (!g.moved && Math.hypot(dx, dy) < 4) return;
    if (!g.moved) {
      e.currentTarget.setPointerCapture(e.pointerId);
      g.moved = true;
      setHover('');
    }
    if (g.id) setOffsets(new Map(offsets).set(g.id, { x: g.origin.x + dx / scale, y: g.origin.y + dy / scale }));
    else setView({ scale: view.scale, x: g.origin.x + dx, y: g.origin.y + dy });
  }

  function targetEvents(id: string, node = false) {
    return {
      role: 'button', tabIndex: 0, 'aria-pressed': id === selectedId,
      onMouseEnter: () => { if (!grab.current) setHover(id); },
      onMouseLeave: () => setHover(''),
      onFocus: () => setHover(id),
      onBlur: () => setHover(''),
      onClick: () => onSelect(id),
      onDoubleClick: node ? () => onFocus(id) : undefined,
      onKeyDown: (e: React.KeyboardEvent<SVGGElement>) => {
        if (e.key !== 'Enter' && e.key !== ' ') return;
        e.preventDefault();
        if (node && e.shiftKey) onFocus(id);
        else onSelect(id);
      },
    };
  }
  return <>
    <svg ref={canvas} className="gc-scene" width="100%" height="100%" tabIndex={0} role="group"
      aria-label="知识图谱。方向键平移，加减缩放，0 复位。回车选择节点，Shift 加回车聚焦。"
      onKeyDown={e => {
        if (e.key === 'Escape') { setHover(''); onSelect(''); return; }
        const delta: Record<string, number[]> = { ArrowLeft: [-36, 0], ArrowRight: [36, 0], ArrowUp: [0, -36], ArrowDown: [0, 36] };
        if (e.key === '0') reset();
        else if (['+', '=', '-'].includes(e.key)) setView(v => zoom(v, e.key === '-' ? .8 : 1.25));
        else if (delta[e.key]) setView(v => ({ ...v, x: v.x + delta[e.key][0], y: v.y + delta[e.key][1] }));
        else return;
        e.preventDefault();
      }}
      onPointerDown={down} onPointerMove={move}
      onPointerUp={e => {
        const g = grab.current;
        if (g?.pointer !== e.pointerId) return;
        if (!g.moved && e.target === e.currentTarget) onSelect('');
        grab.current = null;
      }}
      onPointerCancel={() => { grab.current = null; }}
      onPointerLeave={() => { if (!grab.current?.moved) grab.current = null; setHover(''); }}>
      <g transform={'translate(' + cx + ' ' + cy + ') scale(' + scale + ')'}>
        {edges.map(e => {
          const emphasized = lit.has(e.id);
          const kind = e.b.kind !== 'paper' ? e.b.kind : pairColors[e.kind] ?? 'paper';
          const dash = ['topic', 'semantic', 'shared', 'mentions', 'author'].includes(e.kind);
          const show = active === e.id || (e.fits && (emphasized || edges.length <= 18 || scale >= .95));
          return <g key={e.id} className={'gc-link gc-' + kind + (emphasized ? ' gc-hot' : '')}
            opacity={muted(e.id) ? .17 : 1} aria-label={e.a.label + ' ' + e.label + ' ' + e.b.label}
            {...targetEvents(e.id)}>
            <path d={e.path} fill="none" stroke="transparent" strokeWidth={16} />
            <path d={e.path} fill="none" stroke="currentColor" strokeWidth={emphasized ? 2.6 : 1.7}
              strokeDasharray={dash ? '5 4' : undefined} strokeOpacity={emphasized ? .92 : .58} />
            {e.directed && <path d="M0 0L-10 -4.5L-8 0L-10 4.5Z" fill="currentColor"
              transform={'translate(' + e.end.x + ' ' + e.end.y + ') rotate(' + e.angle + ')'} />}
            {show && <g transform={'translate(' + e.at.x + ' ' + e.at.y + ')'}>
              <rect x={-e.w / 2} y={-10} width={e.w} height={20} rx={6} />
              <text textAnchor="middle" y={4}>{e.label}</text>
            </g>}
          </g>;
        })}
        {points.map(p => {
          const paper = p.kind === 'paper';
          const rx = p.kind === 'dataset' ? 20 : p.kind === 'topic' ? 14 : paper ? 12 : 7;
          return <g key={p.id} data-vertex={p.id} transform={'translate(' + p.x + ' ' + p.y + ')'}
            className={'gc-vertex gc-' + p.kind + (active === p.id || selectedId === p.id ? ' gc-hot' : '')}
            opacity={muted(p.id) ? .34 : 1} aria-label={p.label} {...targetEvents(p.id, true)}>
            <rect className="gc-ring" x={-p.w / 2 - 4} y={-p.h / 2 - 4} width={p.w + 8} height={p.h + 8} rx={rx + 4} />
            <rect className="gc-shape" x={-p.w / 2} y={-p.h / 2} width={p.w} height={p.h} rx={rx} />
            {p.second === undefined ? <>
              <path transform={'translate(' + (13 - p.w / 2) + ' -9) scale(.75)'} d={glyphs[p.kind]}
                stroke="currentColor" fill="none" strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
              <text textAnchor="middle" x={12} y={5}>{p.text}</text>
            </> : <text textAnchor="middle" y={p.second ? -3 : 4} style={{ fontSize: 12 }}>
              {p.text}{p.second && <tspan x={0} dy={15}>{p.second}</tspan>}
            </text>}
          </g>;
        })}
      </g>
    </svg>
    {marker && <div role="tooltip" className="gc-tip" style={{
      left: clamp(cx + marker.x * scale - tooltipWidth / 2, 8, width - tooltipWidth - 8), width: tooltipWidth,
      ...(tooltipY < height / 2 ? { top: Math.max(6, tooltipY + 32 * scale) } :
        { bottom: Math.max(6, height - tooltipY + 32 * scale) }),
    }}>
      {tip && <><strong>{tip.label}</strong>{tip.description && <p>{tip.description}</p>}</>}
      {linkTip && <strong>{linkTip.a.label} · {linkTip.label} · {linkTip.b.label}</strong>}
    </div>}
    <div className="gc-hint">拖动节点或画布 · Ctrl + 滚轮缩放</div>
    <div className="gc-controls" role="group" aria-label="图谱视图">
      <button type="button" aria-label="缩小图谱" disabled={view.scale <= .4} onClick={() => setView(v => zoom(v, .8))}>−</button>
      <output>{Math.round(view.scale * 100)}%</output>
      <button type="button" aria-label="放大图谱" disabled={view.scale >= 10} onClick={() => setView(v => zoom(v, 1.25))}>+</button>
      <button type="button" title="恢复布局并适应画布" onClick={reset}>复位</button>
    </div>
  </>;
}
