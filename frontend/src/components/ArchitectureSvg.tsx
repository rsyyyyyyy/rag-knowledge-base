import { forwardRef, useId } from 'react';
import { edgePath, colors, type Architecture, type Block } from './architectureLayout';
import { stageHeadings } from './paperDiagram';

const font = 'Arial, Microsoft YaHei, Noto Sans CJK SC, sans-serif';

function symbol({kind}: Block, color: string) {
  if (kind === 'encoder' || kind === 'matrix' || kind === 'vector') {
    const cols = kind === 'vector' ? 1 : 4;
    return <g fill={color}>
      {Array.from({length:cols*3},(_,i) => <rect key={i} x={cols===1?2:i%cols*6} y={Math.floor(i/cols)*6+2}
        width={cols===1?18:4.8} height={4.8} opacity={.35 + ((i*7)%5)*.16} />)}
    </g>;
  }
  if (kind === 'attention') return <g stroke={color} fill="none" strokeWidth="1.6">
    <path d="M0 11 Q11 -5 22 11 Q11 27 0 11Z" /><circle cx="11" cy="11" r="3.5" fill={color} />
  </g>;
  if (kind === 'fusion') return <g stroke={color} strokeWidth="1.8" fill="none">
    <path d="M0 2 H5 L13 11 H22 M0 20 H5 L13 11" /><circle cx="13" cy="11" r="2.3" fill={color}/>
  </g>;
  return null;
}
type Props = { graph: Architecture; scale?: number; selected?: string; interactive?: boolean };
export default forwardRef<SVGSVGElement, Props>(function ArchitectureSvg({ graph, scale = 1, selected, interactive }, ref) {
  const { width, height, nodes, edges, direction } = graph;
  const marker = 'arrow' + useId().replace(/[^a-z0-9]/gi, '');
  const horizontal = direction === 'LR';
  return <svg ref={ref} role="img" aria-label="架构模块与连接关系" xmlns="http://www.w3.org/2000/svg"
      width={width * scale} height={height * scale} viewBox={'0 0 ' + width + ' ' + height}>
    <rect width={width} height={height} fill="#fff"/>
    <defs><marker id={marker} markerWidth="8" markerHeight="8" refX="7.8" refY="4" orient="auto" markerUnits="userSpaceOnUse">
      <path d="M0 0 L8 4 L0 8 Z" fill="#344963" />
    </marker></defs>
    {direction && stageHeadings(graph).map(({start,end,title,lines},i) => <g key={i}>
      <title>{title}</title>
      <path d={horizontal ? 'M'+start+' 61 H'+end : 'M108 '+start+' V'+end} stroke="#acbacb" strokeWidth="1.25" />
      {lines.map((line,j) => <text key={j} fill="#273e59" fontFamily={font} fontWeight="bold" fontSize="14"
        x={horizontal ? (start+end)/2 : 54}
        y={(horizontal ? 36 : (start+end)/2 + 5) + (j - (lines.length-1)/2)*17} textAnchor="middle">{line}</text>)}
    </g>)}
    {edges.map(({from,to,points}) => {
      const key=from+'-'+to;
      const d=direction ? 'M'+points.map(p=>p.x+' '+p.y).join(' L') : edgePath(points);
      return <g key={key} data-route={interactive ? key : undefined}>
        <title>{nodes.find(n=>n.id===from)?.label} → {nodes.find(n=>n.id===to)?.label}</title>
        {interactive && <path d={d} fill="none" stroke="transparent" strokeWidth="13" />}
        <path d={d} fill="none" stroke={selected===key?'#1762f2':'#344963'} strokeWidth={selected===key?3:1.65}
          strokeLinejoin="round" markerEnd={'url(#' + marker + ')'} />
      </g>;
    })}
    {nodes.map(n => {
      const { id,x,y,width:w,height:h,lines,label }=n;
      const [fill,stroke]=colors(n);
      const glyph=symbol(n,stroke);
      return <g key={id} data-block={interactive ? id : undefined}>
        <title>{n.stage ? n.stage+' · '+label : label}</title>
        {selected===id && <rect x={x-w/2-4} y={y-h/2-4} width={w+8} height={h+8} rx="7" fill="none" stroke="#2867e8" strokeWidth="2" strokeDasharray="5 3"/>}
        <rect x={x-w/2} y={y-h/2} width={w} height={h} rx="4" fill={fill} stroke={stroke} strokeWidth="1.5"/>
        {glyph && <g transform={'translate('+(x-w/2+12)+' '+(y-11)+')'}>{glyph}</g>}
        {lines.map((line,i) => <text key={i} x={x+(glyph?16:0)} y={y+5+(i-(lines.length-1)/2)*20}
          textAnchor="middle" fontFamily={font} fontWeight="600" fontSize="15" fill="#152c44">{line}</text>)}
      </g>;
    })}
  </svg>;
});
