import { useLayoutEffect, useRef, useState } from 'react';
import { Button } from 'antd';
import type { Architecture } from './architectureLayout';
import { arrangeDiagram } from './diagramEngine';
import { blocksFor, crossesBlock, diagramSpec, maxEdges, maxNodes, mmWidth, moveBlock, overlap, type DiagramSpec, type Direction, type Paper } from './paperDiagram';
import ArchitectureSvg from './ArchitectureSvg';
import DiagramInspector from './DiagramInspector';
import './academic-studio.css';
import './diagram.css';

type Props = { graph: Architecture; inline?: boolean; onChange?: (graph: Architecture) => void; disabled?: boolean };
type Controls = { toggle: () => void; full: boolean; undo: () => void; redo: () => void; canUndo: boolean; canRedo: boolean };

function Viewer({ graph, full, toggle, onChange, disabled, undo, redo, canUndo, canRedo }: Props & Controls) {
  const canvas = useRef<HTMLDivElement>(null);
  const svg = useRef<SVGSVGElement>(null);
  const [fit, setFit] = useState(1);
  const [zoom, setZoom] = useState<number | 'fit'>('fit');
  const [selected, select] = useState('');
  const [error,setError] = useState('');
  const [pending,setPending] = useState(false);
  const [dragging,setDragging] = useState<Architecture>();
  const drag = useRef<{id:string;x:number;y:number}>();
  const busy = disabled || pending;
  const scale = zoom === 'fit' ? fit : zoom;
  const { width, height, nodes, edges } = graph;
  const previewHeight = Math.max(280, Math.min(550, Math.ceil(height * .96) + 32));
  const paper = graph.paper || 'double';
  const fontPt = 15 * mmWidth(paper) * 72 / (25.4 * width);
  const live = useRef(false);
  useLayoutEffect(() => {
    live.current = true;
    const el = canvas.current!;
    const observer = new ResizeObserver(([entry]) => {
      const box = entry.contentRect;
      if (box.width && box.height) setFit(Math.min((box.width - 2) / width, (box.height - 2) / height, full ? 2.5 : 1.4));
    });
    observer.observe(el);
    return () => { live.current = false; observer.disconnect(); };
  }, [full, width, height]);

  function resize(next: number | 'fit') {
    const el = canvas.current!;
    const x = (el.scrollLeft + el.clientWidth / 2) / el.scrollWidth;
    const y = (el.scrollTop + el.clientHeight / 2) / el.scrollHeight;
    setZoom(next);
    requestAnimationFrame(() => el.scrollTo(x * el.scrollWidth - el.clientWidth / 2, y * el.scrollHeight - el.clientHeight / 2));
  }

  async function save(format: 'svg'|'pdf'|'png') {
    setError('');
    setPending(true);
    try {
      const { exportDiagram } = await import('./diagramExport');
      if (svg.current) await exportDiagram(svg.current, graph, format);
    } catch { setError('导出未完成，请重试或改用 SVG。'); }
    finally { setPending(false); }
  }

  async function layout(spec: DiagramSpec, direction: Direction | 'auto', size: Paper, edit=false) {
    if (!onChange || busy) return;
    setError('');
    setPending(true);
    try {
      const boxes = blocksFor(spec);
      // Cosmetic edits must not erase manually positioned modules.
      const keep = edit && graph.direction && nodes.length===boxes.length && edges.length===spec.edges.length &&
        nodes.every((n,i) => n.id===boxes[i].id && n.width===boxes[i].width && n.height===boxes[i].height && n.stage===boxes[i].stage) &&
        edges.every((e,i) => e.from===spec.edges[i].from && e.to===spec.edges[i].to);
      const next = keep ? {...graph, nodes:boxes.map((n,i)=>({...n,x:nodes[i].x,y:nodes[i].y}))}
        : await arrangeDiagram(spec,direction,size);
      if (live.current) {
        onChange(next);
        select('');
        if (!keep) setZoom('fit');
      }
    } catch (err) { setError(err instanceof Error ? err.message : '自动排版失败'); }
    finally { setPending(false); }
  }

  return <div className="aw-flow">
    <div className="aw-flow-bar">
      <span>{nodes.length} 个模块 · {edges.length} 条连线</span>
      <div className="aw-row">
        <Button size="small" aria-label="缩小" disabled={scale <= .05} onClick={() => resize(Math.max(.05, scale / 1.2))}>−</Button>
        <span className="aw-flow-percent">{Math.round(scale * 100)}%</span>
        <Button size="small" aria-label="放大" disabled={scale >= 5} onClick={() => resize(Math.min(5, scale * 1.2))}>+</Button>
        <Button size="small" onClick={() => resize('fit')}>适应窗口</Button>
        {(['svg','png','pdf'] as const).map(format=><Button key={format} size="small" disabled={busy}
          onClick={()=>void save(format)} title={format==='svg'?'矢量图，可编辑文字':'高清栅格图'}>{format.toUpperCase()}</Button>)}
        <Button size="small" type="primary" disabled={pending} onClick={()=>{select('');toggle()}}>{full ? '退出全屏' : '全屏查看 ↗'}</Button>
      </div>
    </div>
    {onChange && <div className="aw-row nm-tools">
      <select aria-label="论文栏宽" value={paper} disabled={busy}
        onChange={e=>void layout(diagramSpec(graph),'auto',e.target.value as Paper)}>
        <option value="double">双栏横跨 · 180 mm</option><option value="single">单栏 · 90 mm</option>
      </select>
      <Button size="small" disabled={busy} onClick={()=>void layout(diagramSpec(graph),'auto',paper)}>自动排版</Button>
      {(['LR','TB'] as const).map(d=><Button key={d} size="small" disabled={busy} aria-pressed={d===graph.direction}
        onClick={()=>void layout(diagramSpec(graph),d,paper)}>{d==='LR'?'横向':'纵向'}</Button>)}
      <Button size="small" disabled={busy || nodes.length>=maxNodes || edges.length>=maxEdges} onClick={()=>select('add-node')}>＋ 模块</Button>
      <Button size="small" disabled={busy || edges.length>=maxEdges} onClick={()=>select('add-edge')}>＋ 连线</Button>
      <Button size="small" disabled={busy || !canUndo} onClick={()=>{select('');setError('');undo()}}>撤销</Button>
      <Button size="small" disabled={busy || !canRedo} onClick={()=>{select('');setError('');redo()}}>重做</Button>
    </div>}
    <div className="aw-flow-canvas" ref={canvas}
      style={full ? undefined : { height: previewHeight }}
      onPointerDown={e => {
        if (e.button!==0 || busy) return;
        const hit = onChange && (e.target as Element).closest<SVGGElement>('[data-block],[data-route]');
        setError('');
        if (hit) {
          const id=hit.dataset.block;
          if (id) drag.current={id,x:e.clientX,y:e.clientY};
          else select(hit.dataset.route || '');
        } else select('');
        if (drag.current || e.pointerType==='mouse') e.currentTarget.setPointerCapture(e.pointerId);
      }}
      onPointerMove={e => {
        if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
        const start=drag.current;
        if (start) setDragging(moveBlock(graph,start.id,(e.clientX-start.x)/scale,(e.clientY-start.y)/scale));
        else if(e.pointerType==='mouse') e.currentTarget.scrollBy(-e.movementX,-e.movementY);
      }}
      onPointerCancel={()=>{drag.current=undefined;setDragging(undefined)}}
      onPointerUp={e=>{
        const start=drag.current;
        drag.current=undefined;
        setDragging(undefined);
        if (!start || !onChange) return;
        const dx=e.clientX-start.x, dy=e.clientY-start.y;
        if (Math.hypot(dx,dy)<4) {select(start.id);return}
        const next=moveBlock(graph,start.id,dx/scale,dy/scale);
        if (overlap(next.nodes)) setError('模块不能相互覆盖，请换一个位置。');
        else if (crossesBlock(next)) setError('该位置会让连线穿过模块，请缩短拖动距离或使用自动排版。');
        else {select('');onChange(next)}
      }}>
      <ArchitectureSvg ref={svg} graph={dragging||graph} scale={scale} selected={selected} interactive={!!onChange} />
    </div>
    {!!selected && onChange && <DiagramInspector graph={graph} key={selected} selected={selected} close={()=>select('')}
      disabled={!!busy} apply={spec=>void layout(spec,graph.direction || 'auto',paper,true)}/>}
    {onChange && <div className="nm-hint">
      <span>{pending?'正在处理…':'点击模块或箭头编辑，拖动模块调位。结构或尺寸变化时自动重排。'}</span>
      <span className={fontPt<6?'nm-notice':''}>印刷字号约 {fontPt.toFixed(1)} pt{fontPt<6?' · 建议切换方向、加宽或拆图':''}</span>
    </div>}
    {error && <p className="nm-error" role="alert">{error}</p>}
  </div>;
}

export default function ArchitectureFigure(props: Props) {
  const { graph, inline, onChange } = props;
  const dialog = useRef<HTMLDialogElement>(null);
  const [full, setFull] = useState(false);
  const [past,setPast] = useState<Architecture[]>([]);
  const [future,setFuture] = useState<Architecture[]>([]);
  const controls = {
    ...props,
    onChange:onChange && ((next:Architecture)=>{setPast([...past.slice(-29),graph]);setFuture([]);onChange(next)}),
    canUndo:!!past.length,canRedo:!!future.length,
    undo:()=>{setFuture([...future,graph]);setPast(past.slice(0,-1));onChange?.(past.at(-1)!)},
    redo:()=>{setPast([...past,graph]);setFuture(future.slice(0,-1));onChange?.(future.at(-1)!)},
  };
  function expand() {
    setFull(true);
    dialog.current?.showModal();
  }
  const isolated = graph.nodes.filter(n => n.role === 'isolated');
  return <>
    {isolated.length > 0 && <p className="rs-warning">以下模块未连接，请核对。{isolated.map(n => n.label).join('、')}</p>}
    {inline ? <figure className="aw-paper-figure">
      <button type="button" onClick={expand} aria-label="放大查看架构图">
        <ArchitectureSvg graph={graph} />
        <span>全屏查看 ↗</span>
      </button>
    </figure> : <Viewer {...controls} full={false} toggle={expand} />}
    <dialog className="aw-flow-dialog" ref={dialog} aria-label="架构图全屏预览" onClose={() => setFull(false)}>
      {full && <Viewer {...controls} full toggle={() => dialog.current?.close()} />}
    </dialog>
  </>;
}
