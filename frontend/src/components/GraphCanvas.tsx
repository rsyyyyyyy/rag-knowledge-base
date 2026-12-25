import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { PointerEvent as ReactPointerEvent } from 'react';
import type { Link, Node } from './graphModel';
import { layoutConceptRows, layoutMethodRows, type GraphVertex as Vertex } from './methodLayout';
import { conceptRoutes, rowCurve } from './graphRoutes';
import './graph-canvas.css';

export type CanvasNode = Node;
export type CanvasLink = Link;
type Props = {
  nodes: CanvasNode[]; links: CanvasLink[]; selectedId: string; highlightIds: string[];
  onSelect: (id: string) => void; onFocus: (id: string) => void;
};
type Point = { x: number; y: number };
type View = Point & { scale: number };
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
  if (compact || (node.kind === 'problem' && widthOf(node.label, 13) > 113)) {
    const chars = Array.from(node.label);
    const lineWidth = compact ? 66 : 156;
    function line(capacity: number) {
      let result = '';
      while (chars.length && widthOf(result + chars[0], 12) <= capacity) result += chars.shift();
      return result;
    }
    const total = widthOf(node.label, 12);
    const text = line(total > lineWidth ? Math.min(lineWidth, total / 2 + 6) : lineWidth);
    let second = line(lineWidth);
    if (chars.length) {
      const tail = Array.from(second);
      while (widthOf(tail.join('') + '…', 12) > lineWidth) tail.pop();
      second = tail.join('') + '…';
    }
    const w = compact ? 82 : Math.max(widthOf(text, 12), widthOf(second, 12)) + 22;
    return { ...node, x: 0, y: 0, text, second, w, h: compact || !second ? 40 : 46 };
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

function layout(nodes: CanvasNode[], links: CanvasLink[], width: number, height: number, expanded: ReadonlySet<string>) {
  const compact = width < 505 || (width < 620 && nodes.some(n => n.kind === 'method'));
  const points = nodes.map(n => vertex(n, compact));
  if (points.some(p => p.kind === 'method')) return layoutMethodRows(points, links, width, height, expanded);
  if (points.some(p => p.kind !== 'paper')) return layoutConceptRows(points, links, width, height);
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

function endPoint(node: Vertex, toward: Point) {
  const dx = toward.x - node.x, dy = toward.y - node.y;
  const f = Math.min((node.w / 2 + 2) / Math.abs(dx || .001), (node.h / 2 + 2) / Math.abs(dy || .001));
  return between(node, toward, f);
}

function freeCurve(a: Vertex, b: Vertex, points: Vertex[], index: number) {
  const distanceAB = Math.max(1, distance(a, b));
  const dx = (b.x - a.x) / distanceAB, dy = (b.y - a.y) / distanceAB;
  // Route long same-band links around intervening papers.
  const sameBand = Math.abs(a.x - b.x) < 60 && distanceAB > 136
    && points.some(p => p !== a && p !== b && Math.abs(p.x - a.x) < p.w / 2
      && (p.y - a.y) * (p.y - b.y) < 0);
  const bend = (sameBand ? Math.min(255, distanceAB * .76) : 0)
    + (index ? Math.ceil(index / 2) * (index % 2 ? 70 : -70) * (a.id < b.id ? 1 : -1) : 0);
  const mid = between(a, b, .5);
  const control = { x: mid.x - dy * bend, y: mid.y + dx * bend };
  const start = endPoint(a, control), end = endPoint(b, control);
  const path = 'M' + start.x + ',' + start.y + 'Q' + control.x + ',' + control.y + ' ' + end.x + ',' + end.y;
  const angle = Math.atan2(end.y - control.y, end.x - control.x) * 180 / Math.PI;
  return { path, end, angle, pointAt: (t: number) => between(between(start, control, t), between(control, end, t), t) };
}

function edgesFor(points: Vertex[], links: CanvasLink[]) {
  const routes = conceptRoutes(points, links);
  const byId = new Map(points.map(p => [p.id, p]));
  const bundles = points.filter(p => p.bundle);
  const occupied: Box[] = [...points];
  const parallel = new Map<string, number>();
  return links.flatMap(link => {
    const a = byId.get(link.source);
    let b = byId.get(link.target);
    // A mention may point to an existing method in another row. It must
    // never introduce a method chip, change the layout or imply actual use.
    if (a && !b && link.kind === 'mentions') {
      const group = bundles.filter(p => {
        const { used, baselines } = p.bundle!;
        return [...used, ...baselines].some(e => e.target === link.target);
      }).sort((p, q) => distance(a, p) - distance(a, q))[0];
      if (group) b = group;
    }
    if (!a || !b || a === b) return [];
    const ports = routes.get(link.id);
    const key = [a.id, b.id].sort().join('|');
    const index = parallel.get(key) ?? 0;
    parallel.set(key, index + 1);
    const curve = ports ? rowCurve(ports.start, ports.end) : freeCurve(a, b, points, index);
    const { path, end, angle } = curve;
    const w = widthOf(link.label, 11) + 14;
    const positions = [.5, .35, .65, .22, .78].map(curve.pointAt);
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
  // Keep manual positioning and zoom when adding/removing a mention overlay.
  const primary = useMemo(() => props.links.filter(link => link.kind !== 'mentions'), [props.links]);
  return <div className="gc-frame" ref={root}>
    {props.nodes.length
      ? <Scene key={[size.width, size.height, ...props.nodes.map(n => n.id), ...primary.map(l => l.id)].join('|')}
          {...props} {...size} primary={primary} />
      : <p className="gc-empty">当前筛选范围没有节点，请调整筛选条件。</p>}
  </div>;
}

type Grab = {
  pointer: number; id?: string; start: Point; origin: Point; moved: boolean;
};

function Scene({ nodes, links, primary, selectedId, highlightIds, onSelect, onFocus, width, height }:
  Props & { width: number; height: number; primary: CanvasLink[] }) {
  const canvas = useRef<SVGSVGElement>(null);
  const viewport = useRef<HTMLDivElement>(null);
  const grab = useRef<Grab | null>(null);
  const [view, setView] = useState<View>(origin);
  const [offsets, setOffsets] = useState(new Map<string, Point>());
  const [hover, setHover] = useState('');
  const [hoverBox, setHoverBox] = useState('');
  const [expanded, setExpanded] = useState(() => new Set(primary
    .filter(e => e.kind === 'compares' && (highlightIds.includes(e.id) || highlightIds.includes(e.target)))
    .map(e => e.source)));
  const fullHeight = Math.max(120, height - 44);
  const initial = useMemo(() => layout(nodes, primary, width, fullHeight, expanded), [nodes, primary, width, fullHeight, expanded]);
  const points = useMemo(() => initial.map(p => ({ ...p, ...offsets.get(p.id) })), [initial, offsets]);
  // Allocate primary labels first, then draw their lines above any dashes.
  const edges = useMemo(() => edgesFor(points, links).sort((a, b) =>
    Number(b.kind === 'mentions') - Number(a.kind === 'mentions')), [points, links]);

  const left = Math.min(...initial.map(p => p.x - p.w / 2));
  const right = Math.max(...initial.map(p => p.x + p.w / 2));
  const top = Math.min(...initial.map(p => p.y - p.h / 2));
  const bottom = Math.max(...initial.map(p => p.y + p.h / 2));
  // Fit short lists, scroll longer ones instead of folding rows into the edge lanes.
  const grouped = initial.some(p => p.kind !== 'paper');
  const rowFit = initial.some(p => p.bundle) ? 1 : clamp((fullHeight - 30) / (bottom - top), .88, 1.06);
  const fit = grouped ? Math.min(rowFit, (width - 36) / (right - left))
    : Math.max(.05, Math.min(1.18, (width - 44) / (right - left), (fullHeight - 30) / (bottom - top)));
  const sceneHeight = grouped ? Math.max(fullHeight, Math.ceil((bottom - top) * fit) + 28) : fullHeight;
  const scale = fit * view.scale;
  const cx = (width - (grouped ? 15 : 0)) / 2 + view.x - (left + right) * scale / 2;
  const cy = sceneHeight / 2 + view.y - (top + bottom) * scale / 2;
  const visible = new Set([...nodes, ...links].map(item => item.id));
  const active = visible.has(hover) ? hover : (visible.has(selectedId) ? selectedId : '');
  const lit = new Set(visible.has(hover) ? [] : highlightIds.filter(id => visible.has(id)));
  if (active && !lit.size) {
    lit.add(active);
    for (const e of links) {
      if (e.id === active || e.source === active || e.target === active) {
        lit.add(e.id); lit.add(e.source); lit.add(e.target);
      }
    }
  } else {
    for (const e of links) if (lit.has(e.id)) { lit.add(e.source); lit.add(e.target); }
  }
  const muted = (id: string) => lit.size > 0 && !lit.has(id) && id !== selectedId;
  const tip = points.find(p => p.id === hover);
  const methodTip = nodes.find(n => n.kind === 'method' && n.id === hover);
  const methodBox = methodTip && points.find(p => p.id === hoverBox);
  const methodOwners = methodTip && primary.filter(e => e.target === hover)
    .map(e => points.find(p => p.id === e.source)?.label + ' · ' + e.label);
  const linkTip = edges.find(e => e.id === hover);
  const questions = tip && edges.filter(e => e.question && (e.source === tip.id || e.target === tip.id));
  const question = questions?.length === 1 ? questions[0].question : linkTip?.question;
  const marker = tip ?? linkTip?.at ?? methodBox;
  const tooltipWidth = Math.min(width - 16, 254);
  const tooltipY = marker ? cy + marker.y * scale : 0;
  const reset = () => { setView(origin); setOffsets(new Map()); setHover(''); viewport.current?.scrollTo(0, 0); };
  function toggleBaseline(paperId: string) {
    setExpanded(previous => {
      const next = new Set(previous);
      if (next.has(paperId)) next.delete(paperId); else next.add(paperId);
      return next;
    });
    setHover('');
  }

  useEffect(() => {
    const el = canvas.current;
    if (!el) return;
    function wheel(e: WheelEvent) {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      const rect = el!.getBoundingClientRect();
      const x = e.clientX - rect.left - (width - (grouped ? 15 : 0)) / 2, y = e.clientY - rect.top - sceneHeight / 2;
      setView(v => zoom(v, Math.exp(-e.deltaY / 520), x, y));
      setHover('');
    }
    el.addEventListener('wheel', wheel, { passive: false });
    return () => el.removeEventListener('wheel', wheel);
  }, [width, grouped, sceneHeight]);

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

  function targetEvents(id: string, node = false, boxId = '') {
    const showTip = () => { setHover(id); setHoverBox(boxId); };
    return {
      role: 'button', tabIndex: 0, 'aria-pressed': id === selectedId,
      onMouseEnter: () => { if (!grab.current) showTip(); },
      onMouseLeave: () => setHover(''),
      onFocus: showTip,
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
    <div ref={viewport} className={grouped ? 'gc-scroll' : undefined} style={{height: grouped ? fullHeight : height}}>
    <div style={{position: 'relative', height: grouped ? sceneHeight : height}}>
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
        {points.map(p => {
          if (!p.bundle) return null;
          const { paperId, used, baselines } = p.bundle;
          const paper = points.find(n => n.id === paperId)!;
          const a = endPoint(paper, p), b = endPoint(p, paper);
          const hot = lit.has(paperId) || [...used, ...baselines].some(e => lit.has(e.id));
          const { path } = rowCurve(a, b);
          return <g key={p.id} className="gc-link gc-method" aria-label={paper.label + ' 技术方法详情'} {...targetEvents(paperId)}>
            <rect x={(a.x+b.x)/2-9} y={(a.y+b.y)/2-9} width={18} height={18} opacity={0} />
            <path d={path} fill="none" stroke="transparent" strokeWidth={16} />
            <path d={path} strokeWidth={hot ? 2.6 : 1.8} opacity={hot ? 1 : lit.size ? .15 : .75}
              fill="none" stroke="currentColor" strokeDasharray={!used.length ? '5 4' : undefined} />
          </g>;
        })}
        {edges.map(e => {
          const emphasized = lit.has(e.id);
          const kind = e.b.kind !== 'paper' ? e.b.kind : pairColors[e.kind] ?? 'paper';
          const dash = ['topic', 'semantic', 'shared', 'mentions', 'author'].includes(e.kind);
          const show = e.fits && (active === e.id || emphasized || (primary.length <= 12 && scale >= .8));
          return <g key={e.id} className={'gc-link gc-' + kind + (emphasized ? ' gc-hot' : '')}
            opacity={muted(e.id) ? .17 : 1} aria-label={e.a.label + ' ' + e.label + ' ' + (e.b.bundle ? nodes.find(n => n.id === e.target)?.label : e.b.label)}
            {...targetEvents(e.id)}>
            <path d={e.path} fill="none" stroke="transparent" strokeWidth={16} />
            <path d={e.path} fill="none" stroke="currentColor" strokeWidth={emphasized ? 2.6 : 1.7}
              strokeDasharray={dash ? '5 4' : undefined} strokeOpacity={emphasized ? .92 : .58} />
            {e.directed && <path d="M0 0L-9 -3.5L-7 0L-9 3.5Z" fill="currentColor"
              transform={'translate(' + e.end.x + ' ' + e.end.y + ') rotate(' + e.angle + ')'} />}
            {show && <g transform={'translate(' + e.at.x + ' ' + e.at.y + ')'}>
              <rect x={-e.w / 2} y={-10} width={e.w} height={20} rx={6} />
              <text textAnchor="middle" y={4}>{e.label}</text>
            </g>}
          </g>;
        })}
        {points.map(p => {
          if (p.bundle) {
            const { paperId, used, baselines, open, chips, baselineY } = p.bundle;
            const paperName = p.description;
            const toggle = used.length > 0 && baselines.length > 0;
            const baselineHot = baselines.some(e => lit.has(e.id) || lit.has(e.target));
            const hot = lit.has(paperId) || baselineHot || used.some(e => lit.has(e.id) || lit.has(e.target));
            return <g key={p.id} data-vertex={p.id} className="gc-method-box" role="group"
              aria-label={paperName + ' 技术方法'} opacity={lit.size && !hot ? .26 : 1}
              transform={'translate(' + (p.x - p.w/2) + ' ' + (p.y - p.h/2) + ')'}>
              <rect width={p.w} height={p.h} rx={10} className={'gc-method-border' + (hot ? ' gc-emphasis' : '')} />
              {!!used.length && <g className="gc-method-title" aria-label={paperName + ' 使用的技术方法'} {...targetEvents(paperId)}>
                <text x={11} y={20}>本文方法 · {used.length}</text>
              </g>}
              {toggle && <g className={'gc-baseline-toggle' + (baselineHot ? ' gc-emphasis' : '')}
                transform={'translate(' + (p.w-101) + ' 4)'} role="button" aria-expanded={open} tabIndex={0}
                aria-label={paperName + ' 对比基线 ' + baselines.length + ' 项'}
                onClick={() => toggleBaseline(paperId)} onKeyDown={e => {
                  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggleBaseline(paperId); }
                }}>
                <rect width={94} height={23} rx={5} />
                <text x={7} y={16}>对比基线 {baselines.length}</text>
                <path d={open ? 'M78 14l4-4 4 4' : 'M78 10l4 4 4-4'} fill="none" stroke="currentColor" strokeWidth={1.5} />
              </g>}
              {!!baselines.length && open && <text x={11} y={baselineY + 20} className="gc-method-subtitle">
                对比基线 · {baselines.length}
              </text>}
              {chips.map(({link, label, x, y, w}) => {
                const activeChip = lit.has(link.id) || active === link.target || active === link.id;
                return <g key={link.id} className={'gc-chip' + (link.kind === 'compares' ? ' gc-baseline' : '') +
                  (activeChip ? ' gc-emphasis' : '')} aria-label={paperName + ' ' + link.label + ' ' + nodes.find(n => n.id === link.target)?.label}
                  opacity={hot && lit.size && !activeChip ? .5 : 1}
                  transform={'translate(' + x + ' ' + y + ')'} {...targetEvents(link.target, true, p.id)}>
                  <rect width={w} height={23} rx={6} />
                  <text x={w/2} y={16} textAnchor="middle">{label}</text>
                </g>;
              })}
            </g>;
          }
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
      ...(tooltipY < sceneHeight / 2 ? { top: Math.max(6, tooltipY + 32 * scale) } :
        { bottom: Math.max(6, (grouped ? sceneHeight : height) - tooltipY + 32 * scale) }),
    }}>
      {tip && <><strong>{tip.label}</strong>{!question && tip.description && <p>{tip.description}</p>}</>}
      {methodTip && <><strong>{methodTip.label}</strong><p>{methodOwners?.join('，')}</p></>}
      {linkTip && <strong>{linkTip.a.label} · {linkTip.label} · {linkTip.b.bundle ? nodes.find(n => n.id === linkTip.target)?.label : linkTip.b.label}</strong>}
      {question && <p>{question}</p>}
    </div>}
    </div></div>
    <div className="gc-hint">{sceneHeight > fullHeight ? '滚动查看更多 · ' : '拖动节点或画布 · '}Ctrl + 滚轮缩放</div>
    <div className="gc-controls" role="group" aria-label="图谱视图">
      <button type="button" aria-label="缩小图谱" disabled={view.scale <= .4} onClick={() => setView(v => zoom(v, .8))}>−</button>
      <output>{Math.round(view.scale * 100)}%</output>
      <button type="button" aria-label="放大图谱" disabled={view.scale >= 10} onClick={() => setView(v => zoom(v, 1.25))}>+</button>
      <button type="button" title="恢复布局并适应画布" onClick={reset}>复位</button>
    </div>
  </>;
}
