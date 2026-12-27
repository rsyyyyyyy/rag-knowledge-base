import { useState } from 'react';
import { Button } from 'antd';
import { nodeKinds, tones, type Architecture, type Kind, type Tone } from './architectureLayout';
import { diagramSpec, validLabel, type DiagramSpec } from './paperDiagram';

type Props = { graph: Architecture; selected: string; close: () => void;
  apply: (spec: DiagramSpec) => void; disabled: boolean };

export default function DiagramInspector({ graph, selected, close, apply, disabled }: Props) {
  const spec = diagramSpec(graph);
  const node = spec.nodes.find(n=>n.id===selected);
  const edge = spec.edges.find(e=>e.from+'-'+e.to===selected);
  const [label,setLabel]=useState(node?.label || '');
  const [stage,setStage]=useState(node?.stage || '');
  const [kind,setKind]=useState<Kind>(node?.kind || 'process');
  const [tone,setTone]=useState<Tone>(node?.tone || 'auto');
  const [from,setFrom]=useState(edge?.from || spec.nodes[0].id);
  const [to,setTo]=useState(edge?.to || spec.nodes[1].id);
  const [anchor,setAnchor]=useState(spec.nodes.at(-1)!.id);
  const [before,setBefore]=useState(false);
  const linkMode=!!edge || selected==='add-edge';
  const warning = linkMode ? (from===to ? '起点和终点不能相同' :
    spec.edges.some(e=>e!==edge && e.from===from && e.to===to) ? '该连线已存在' : '') :
    !validLabel(label.trim()) || (stage.trim() && !validLabel(stage.trim(),24)) ? '请填写名称，使用中英文、数字或常用连接符。' : '';
  const options=spec.nodes.map(n=><option key={n.id} value={n.id}>{n.id} · {n.label}</option>);
  const deletable = edge ? spec.edges.length>1 : node && spec.nodes.length>2 &&
    spec.edges.some(e=>e.from!==node.id && e.to!==node.id);
  function remove() {
    if (!deletable) return;
    apply({nodes:spec.nodes.filter(n=>n!==node),
      edges:spec.edges.filter(e=>e!==edge && e.from!==node?.id && e.to!==node?.id)});
  }
  function submit() {
    if (disabled || warning) return;
    if (linkMode) {
      if (edge) Object.assign(edge,{from,to});
      else spec.edges.push({from,to});
    } else {
      const props={label:label.trim(),kind,tone,stage:stage.trim()};
      if (node) Object.assign(node,props);
      else {
        let num=1;
        while (spec.nodes.some(n=>n.id==='N'+num)) num++;
        const id='N'+num;
        spec.nodes.push({id,...props});
        spec.edges.push(before?{from:id,to:anchor}:{from:anchor,to:id});
      }
    }
    apply(spec);
  }
  return <form className="nm-inspector" onSubmit={e=>{e.preventDefault();submit()}}>
    {linkMode ? <>
      <label>起点<select value={from} onChange={e=>setFrom(e.target.value)}>{options}</select></label>
      <button type="button" className="nm-swap" onClick={()=>{setTo(from);setFrom(to)}}>交换 ⇄</button>
      <label>终点<select value={to} onChange={e=>setTo(e.target.value)}>{options}</select></label>
    </> : <>
      <label>模块名称<input value={label} maxLength={50} placeholder="必填" onChange={e=>setLabel(e.target.value)}/></label>
      <label>阶段标题<input value={stage} maxLength={24} placeholder="同一阶段填相同名称" onChange={e=>setStage(e.target.value)}/></label>
      <label>类型<select value={kind} onChange={e=>setKind(e.target.value as Kind)}>
        {Object.entries(nodeKinds).map(([key,name])=><option key={key} value={key}>{name}</option>)}
      </select></label>
      <label>配色<select value={tone} onChange={e=>setTone(e.target.value as Tone)}>
        {Object.entries(tones).map(([key,name])=><option key={key} value={key}>{name}</option>)}
      </select></label>
      {!node && <><label>连接到<select value={anchor} onChange={e=>setAnchor(e.target.value)}>{options}</select></label>
        <label>方向<select value={before?'before':'after'} onChange={e=>setBefore(e.target.value==='before')}>
          <option value="after">下游</option><option value="before">上游</option>
        </select></label></>}
    </>}
    <div className="aw-row">
      <Button size="small" type="primary" htmlType="submit" disabled={!!warning || disabled}>应用</Button>
      <Button size="small" disabled={disabled} onClick={close}>取消</Button>
      {(node||edge) && <Button size="small" danger disabled={!deletable || disabled} onClick={remove}
        title={node?'同时移除相邻连线，可撤销':'移除连线，可撤销'}>删除{node?'模块':'连线'}</Button>}
    </div>
    {warning && <span>{warning}</span>}
  </form>;
}
