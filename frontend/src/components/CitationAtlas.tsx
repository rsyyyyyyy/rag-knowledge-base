import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Button, Input } from 'antd';
import { API_BASE_URL, type Source } from '../services/api';
import type { Props } from './ResearchDiscovery';
import { paperName, type Paper } from './graphModel';
import { cardHeight, groupCitations, layers, mapGeometry, mapScope, touches,
  type Bibliography, type Layer, type Pair } from './citationMap';
import './citation-atlas.css';

type Params = {papers:Paper[]; tools:Props};
type Names = Map<string,string>;
const order:Layer[]=['citation','coupling','cocited'];
const examples:Record<Layer,string>={citation:'A → B',coupling:'A → C ← B',cocited:'A ← C → B'};

function namesOf(papers:Paper[]) {
  const names:Names=new Map();
  for (const [i,p] of papers.entries()) {
    const alias=p.title.match(/^([A-Za-z][A-Za-z0-9-]{2,16})\s*[:：]/)?.[1];
    const file=paperName(p);
    const base=alias && file.toLowerCase().startsWith(alias.toLowerCase()) ? alias : file;
    names.set(p.id,[...names.values()].includes(base) ? base+' · '+(i+1) : base);
  }
  return names;
}

function DocumentGlyph() {
  return <svg aria-hidden="true" viewBox="0 0 20 20" width="18" height="18" fill="none"
    stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" strokeLinecap="round">
    <path d="M4 2h8l4 4v12H4z M12 2v5h4M7 10h6M7 13h4"/>
  </svg>;
}

function relationText(pair:Pair, names:Names) {
  const symbol=pair.kind==='citation' ? pair.reciprocal?' ↔ ':' → ' : ' 与 ';
  return names.get(pair.source)!+symbol+names.get(pair.target)!;
}

function CitationGraph({scope,papers,names,active,highlight,select,inspect,preview}:{
  scope:ReturnType<typeof mapScope>; papers:Paper[]; names:Names; active?:Pair;
  highlight:string; select:(pair:Pair)=>void; inspect:(id:string)=>void; preview:(key:string)=>void;
}) {
  const ref=useRef<HTMLDivElement>(null);
  const [width,setWidth]=useState(630);
  const arrow='cite-'+useId().replace(/:/g,'');
  useLayoutEffect(()=>{
    const element=ref.current!;
    const resize=new ResizeObserver(()=>setWidth(element.clientWidth));
    resize.observe(element);
    return ()=>resize.disconnect();
  },[]);
  const {height,boxWidth,centers,paths,dividers}=useMemo(()=>mapGeometry(scope,width),[scope,width]);
  const lit=(pair:Pair)=>highlight===pair.key || touches(pair,highlight);
  const related=new Set(paths.filter(e=>lit(e.pair)).flatMap(e=>[e.pair.source,e.pair.target]));
  const tone=(pair:Pair)=>lit(pair)?'on':highlight?'dim':'idle';
  // Keep hit areas in a stable order when a selected line is raised.
  const ordered=[...paths].sort((a,b)=>Number(lit(a.pair))-Number(lit(b.pair)));
  return <div className="ca-scroll"><div className="ca-canvas" ref={ref} style={{height}} data-compact={boxWidth<144}
    onMouseLeave={()=>preview('')} onClick={e=>{if(e.target===e.currentTarget) inspect('');}}>
    <svg aria-hidden="true" width="100%" height={height} className="ca-paths">
      <defs>
        {['idle','on','dim'].map(state=><marker key={state} id={arrow+state} markerWidth="9" markerHeight="9"
          refX="9" refY="4.5" orient="auto-start-reverse" markerUnits="userSpaceOnUse">
          <path d="M0 0 L9 4.5 L0 9 Z" fill={'var(--ca-'+state+')'}/>
        </marker>)}
      </defs>
      {dividers.map(y=><line key={y} x1="3%" x2="97%" y1={y} y2={y} stroke="var(--rs-rule)" strokeDasharray="5 5"/>)}
      {ordered.map(({pair,d,start})=>{
        const state=tone(pair);
        const marker=pair.kind==='citation'?'url(#'+arrow+state+')':undefined;
        const ink='var(--ca-'+state+')';
        return <g key={pair.key}>
          <path d={d} fill="none" stroke="var(--ca-bg)" strokeWidth="5"/>
          <path d={d} fill="none" stroke={ink} strokeWidth={state==='on'?2.7:1.8}
            strokeDasharray={pair.kind==='cocited'?'5 4':undefined}
            markerStart={pair.reciprocal?marker:undefined} markerEnd={marker}/>
          {marker && !pair.reciprocal && <circle cx={start.x} cy={start.y} r="2.6" fill={ink}/>}
        </g>;
      })}
      {paths.map(({pair,d})=><path key={pair.key} className="ca-hit" d={d}
        onMouseEnter={()=>preview(pair.key)} onMouseLeave={()=>preview('')} onClick={()=>select(pair)}>
        <title>{relationText(pair,names)} · {layers[pair.kind].title}</title>
      </path>)}
    </svg>
    {paths.map(({pair,x,y})=>pair.kind!=='citation' && <button key={pair.key} type="button"
      className="ca-edge" data-tone={tone(pair)} onClick={()=>select(pair)}
      onMouseEnter={()=>preview(pair.key)} onMouseLeave={()=>preview('')}
      title={relationText(pair,names)+' · '+layers[pair.kind].title+' '+pair.evidence.length+' 篇'}
      aria-pressed={active?.key===pair.key} style={{left:x,top:y}}>{pair.evidence.length}</button>)}
    {scope.nodes.map(id=>{
      const p=papers.find(item=>item.id===id)!;
      const {x,y}=centers.get(id)!;
      const name=names.get(id);
      return <button type="button" key={id} className="ca-node" title={p.title} onClick={()=>inspect(id)}
        onMouseEnter={()=>preview(id)} onMouseLeave={()=>preview('')}
        aria-label={'查看论文 '+name} aria-pressed={highlight===id || related.has(id)}
        style={{left:x,top:y,width:boxWidth,height:cardHeight}}>
        <span><DocumentGlyph/><b>{name}</b></span>
        <small><span title={p.authors[0]}>{p.authors[0]||(!p.year?p.filename:'')}</span>{p.year && <time>{p.year}</time>}</small>
      </button>;
    })}
  </div></div>;
}

function ProofLink({proof,label,tools}:{proof:Source;label:string;tools:Props}) {
  return <button className="ca-proof" type="button" title={proof.excerpt} onClick={()=>tools.onPreview(proof)}>
    {label} · {proof.page_index!=null?'第 '+(proof.page_index+1)+' 页':'原文'} ↗
  </button>;
}

function EvidenceList({pair,names,tools}:{pair:Pair;names:Names;tools:Props}) {
  const [filter,setFilter]=useState('');
  const a=names.get(pair.source)!, b=names.get(pair.target)!;
  const citation=pair.kind==='citation', coupling=pair.kind==='coupling';
  const count=pair.evidence.length;
  const text=filter.trim().toLowerCase().replace(/\s/g,'');
  const entries=pair.evidence.filter(e=>(e.title+e.doi).toLowerCase().replace(/\s/g,'').includes(text));
  return <>
    <div className="ca-summary">
      <h3>{a} {citation ? pair.reciprocal?'↔':'→' : '与'} {b}</h3>
      <p>{citation ? pair.reciprocal ? '两篇论文的参考文献中都找到了对方。' : a+' 的参考文献中列出了 '+b+'。' :
        coupling ? '两篇论文共同引用了 '+count+' 篇已识别文献。' : '有 '+count+' 篇所选文献同时引用了这两篇论文。'}</p>
      <Button size="small" onClick={()=>tools.onAnalyze('compare',[pair.source,pair.target])}>对比这两篇</Button>
    </div>
    {count>5 && <Input allowClear size="small" aria-label="筛选引用依据" value={filter}
      onChange={e=>setFilter(e.target.value)} placeholder="按题名或 DOI 筛选"/>}
    <div className="ca-records">
      {!entries.length && <p className="kg-muted">没有符合筛选条件的条目。</p>}
      {entries.map((e,i)=>{
        const witness=e.witness_id && names.get(e.witness_id);
        return <article key={i}>
          <div className="ca-method"><span>{String(i+1).padStart(2,'0')}</span>
            {witness ? witness+' 同时引用' : e.method+' 匹配'}
            {e.doi && <a href={'https://doi.org/'+e.doi} rel="noreferrer" target="_blank" title={e.doi}>DOI ↗</a>}
          </div>
          <p>{e.title}</p>
          <div className="ca-chips">
            <ProofLink proof={e.proof} label={witness?'引用 '+a:names.get(e.proof.id)!} tools={tools}/>
            {e.other_proof && <ProofLink proof={e.other_proof} label={witness?'引用 '+b:b} tools={tools}/>}
          </div>
        </article>;
      })}
    </div>
  </>;
}

function Atlas({data,papers,tools}:Params & {data:Bibliography}) {
  const grouped=useMemo(()=>groupCitations(data),[data]);
  const names=namesOf(papers);
  const [kind,setKind]=useState<Layer>(()=>order.find(k=>grouped[k].length)||'citation');
  const [chosen,setChosen]=useState('');
  const [inspected,setInspected]=useState('');
  const [hover,setHover]=useState('');
  const pairs=grouped[kind];
  const scope=useMemo(()=>mapScope(pairs,papers.map(p=>p.id)),[pairs,papers]);
  const active=scope.visible.find(p=>p.key===chosen);
  const paper=papers.find(p=>p.id===inspected);
  const refs=(id:string)=>data.papers.find(p=>p.id===id)?.reference_count??0;
  const inspect=(id:string)=>{setInspected(id);setChosen('');setHover('');};
  const select=(p:Pair)=>{setChosen(p.key);setInspected('');setHover('');};
  const details=paper ? scope.visible.filter(pair=>touches(pair,paper.id)) : scope.groups.flatMap(g=>g.pairs);
  const highlight=hover||chosen||inspected;
  return <div className="ca-wrap" data-layer={kind}>
    <div className="ca-layers" role="group" aria-label="引用关系类型">
      {order.map(key=><button type="button" key={key} aria-pressed={key===kind}
        onClick={()=>{setKind(key);inspect('');}}>
        {layers[key].title}<span>{grouped[key].length} 对</span>
      </button>)}
      <small>仅核对所选 {papers.length} 篇的参考文献</small>
    </div>
    <div className="ca-content">
      <section className="ca-main" aria-label="引用关系图">
        <div className="ca-guide"><b>{examples[kind]}</b>{layers[kind].hint}
          {!!scope.groups.length && <span>{scope.groups.length} 组 · {scope.nodes.length} 篇 · {scope.visible.length} 对</span>}
        </div>
        {scope.visible.length ? <CitationGraph scope={scope} papers={papers} names={names} active={active}
          highlight={highlight} select={select} inspect={inspect} preview={setHover}/> :
          <div className="ca-empty"><DocumentGlyph/>
            <b>{papers.length<(kind==='cocited'?3:2) ? '请至少选择 '+(kind==='cocited'?3:2)+' 篇论文' :
              '在当前范围内未检出'+layers[kind].title}</b>
            <p>仅统计已解析、可回查的条目。扫描件、缺失的题录或版面断行可能造成漏检。</p>
          </div>}
        {!!scope.isolated.length && <div className="ca-outside">
          <span>未检出{layers[kind].title}</span>
          {scope.isolated.map(id=><button key={id} type="button" onClick={()=>inspect(id)}
            aria-pressed={id===inspected}><DocumentGlyph/>{names.get(id)}{!refs(id)&&' · 题录不足'}</button>)}
        </div>}
        <div className="ca-footer">{scope.visible.length>0 && '悬停高亮关联，点连线查看依据，点论文查看详情。'}仅按原文题录匹配。</div>
      </section>
      <aside className="ca-detail" aria-label="引用依据" key={paper?.id??active?.key??kind}>
        {(paper||active) && <button className="kg-text" type="button" onClick={()=>inspect('')}>← 返回关系总览</button>}
        {active ? <EvidenceList pair={active} names={names} tools={tools}/> : <>
          {paper ? <>
            <h3>{paper.title}</h3>
            <p className="kg-muted">{[paper.year,...paper.authors.slice(0,3)].filter(Boolean).join(' · ')}</p>
            <div className="ca-chips"><Button size="small" onClick={()=>tools.onOpen(paper.id)}>阅读原文</Button></div>
            <p>已识别 {refs(paper.id)} 条参考文献，本层匹配 {details.length} 篇所选论文。</p>
          </> : details.length ? <h3>关系总览 <small>{details.length} 对</small></h3> : <>
            <h3>已识别的参考文献</h3>
            {papers.map(p=><button className="ca-pair" type="button" key={p.id} onClick={()=>inspect(p.id)}>
              {names.get(p.id)}<span>{refs(p.id)} 条 ›</span></button>)}
            <p className="kg-muted">可切换上方关系类型，或通过「联网发现」查找库外引用。</p>
          </>}
          <div className="ca-list">{details.map(pair=>
            <button type="button" key={pair.key} className="ca-pair" onClick={()=>select(pair)}
              onMouseEnter={()=>setHover(pair.key)} onMouseLeave={()=>setHover('')}
              onFocus={()=>setHover(pair.key)} onBlur={()=>setHover('')}
              data-lit={highlight===pair.key||touches(pair,highlight)}>
              <b title={relationText(pair,names)}>{relationText(pair,names)}</b>
              <span>{pair.kind==='citation'?'依据':pair.evidence.length+' 篇'} ›</span>
            </button>)}</div>
        </>}
      </aside>
    </div>
  </div>;
}

function LoadAtlas({papers,tools}:Params) {
  const [data,setData]=useState<Bibliography>();
  const [error,setError]=useState('');
  const [attempt,setAttempt]=useState(0);
  const payload=JSON.stringify({document_ids:papers.map(p=>p.id)});
  useEffect(()=>{
    const ctrl=new AbortController();
    fetch(API_BASE_URL+'/research/discovery/bibliography',{
      method:'POST',body:payload,headers:{'Content-Type':'application/json'},signal:ctrl.signal,
    }).then(async res=>{
      const body=await res.json().catch(()=>null);
      if(!res.ok||!Array.isArray(body?.papers)||!Array.isArray(body?.links)) throw new Error(
        res.status===404?'请重启后端以加载引用关系接口。':typeof body?.detail==='string'?body.detail:'暂时无法读取参考文献。');
      if(!ctrl.signal.aborted) setData(body);
    }).catch(err=>{if(!ctrl.signal.aborted) setError(err.message||'无法连接本机服务。');});
    return ()=>ctrl.abort();
  },[payload,attempt]);
  if(error) return <div className="ca-empty" role="alert">{error}
    <Button size="small" onClick={()=>{setError('');setAttempt(n=>n+1);}}>重新读取</Button></div>;
  if(!data) return <p role="status" className="ca-empty">正在核对本地参考文献…</p>;
  if(papers.some(p=>!data.papers.some(row=>row.id===p.id && (!p.version_id||row.version_id===p.version_id))))
    return <p className="ca-empty" role="alert">论文版本发生变化，请刷新图谱后重新查看。</p>;
  return <Atlas data={data} papers={papers} tools={tools}/>;
}

export default function CitationAtlas({papers,tools}:Params) {
  return papers.length?<LoadAtlas key={JSON.stringify(papers.map(p=>[p.id,p.version_id]))} papers={papers} tools={tools}/>:
    <div className="ca-empty">请选择需要核对引用关系的论文。</div>;
}
