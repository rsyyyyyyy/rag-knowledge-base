import { useEffect, useMemo, useRef, useState } from 'react';
import { Button, Input, Modal, Select } from 'antd';
import { API_BASE_URL, type OnlinePaper } from '../services/api';
import type { Props } from './ResearchDiscovery';
import CitationAtlas from './CitationAtlas';
import OnlinePaperActions from './OnlinePaperActions';
import { paperName, type Model } from './graphModel';
import { filteredResults, isClue, cardLabels, relationLabel, type Candidate, type Expansion, type Plan,
  type Query, type Reason, type Seed } from './paperRelationsModel';
import './paper-relations.css';

type Page = {query: Query; result: Expansion; selection: string; group: string; filter: string; page: number};
const tabs = [['all','全部引用关系'], ['reference','种子引用的论文'], ['cited','引用种子的论文'], ['shared','共同参考'], ['clues','更多线索']];
const firstPage = {selection: '', group: '', filter: 'all', page: 0};
const shortName = (s: Seed) => s.filename ? s.filename.replace(/\.pdf$/i, '') : s.title;
const byline = (p: Candidate) => [p.year, p.authors.slice(0,2).join('、') + (p.authors.length > 2 ? ' 等' : ''), p.venue].filter(Boolean).join(' · ');

async function request<T>(action: 'plan'|'expand'|'lookup', data: Query | {identifier: string}, signal: AbortSignal): Promise<T> {
  const res = await fetch(API_BASE_URL + '/research/discovery/' + action, {
    method: 'POST', signal, headers: {'Content-Type':'application/json'}, body: JSON.stringify(data),
  });
  const result = await res.json().catch(() => null);
  if (!res.ok || !result) throw new Error(res.status === 404 && result?.detail === 'Not Found' ?
    '当前后端未加载论文发现接口，请重启新版后端。' :
    typeof result?.detail === 'string' ? result.detail : '读取失败，请检查种子选择或本地服务。');
  return result as T;
}

function IdentifySeed({seed, disabled, confirm}: {seed: Seed; disabled: boolean; confirm: (id: string)=>void}) {
  const [identifier, setIdentifier] = useState('');
  const [record, setRecord] = useState<OnlinePaper>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const pending = useRef<AbortController | null>(null);
  useEffect(() => () => pending.current?.abort(), []);
  async function lookup() {
    if (busy || disabled || !identifier.trim()) return;
    const ctl = new AbortController();
    pending.current = ctl;
    setBusy(true); setError(''); setRecord(undefined);
    const timer = window.setTimeout(()=>ctl.abort(), 18000);
    try {
      const paper = await request<OnlinePaper>('lookup', {identifier:identifier.trim()}, ctl.signal);
      if (!ctl.signal.aborted) setRecord(paper);
    } catch (e) {
      setError(ctl.signal.aborted ? '查询超时，请稍后重试。' : e instanceof Error ? e.message : '题录查询失败。');
    } finally {
      window.clearTimeout(timer);
      setBusy(false);
    }
  }
  const choices = record ? [record] : seed.choices ?? [];
  return <div className="pr-identify">
    <b>{shortName(seed)} · {seed.title}</b>
    <div className="pr-line">
      <Input size="small" aria-label={shortName(seed)+' 的公开编号'} placeholder="可填写 DOI 或 OpenAlex 编号（W 开头）"
        maxLength={500} value={identifier} disabled={disabled || busy} allowClear
        onChange={e=>{setIdentifier(e.target.value);setRecord(undefined);setError('');}}/>
      <Button size="small" loading={busy} disabled={disabled || !identifier.trim()} onClick={()=>void lookup()}>联网核对编号</Button>
    </div>
    {error && <p role="alert">{error}</p>}
    {!!choices.length && <p>请核对题名、年份和作者。确认后仅用于本次检索，不改动知识库。</p>}
    {choices.map(p=><div key={p.id} className="pr-line">
      <a href={p.source_url} target="_blank" rel="noreferrer">{[p.title,p.year,p.authors.slice(0,2).join('、')].filter(Boolean).join(' · ')} ↗</a>
      <Button size="small" disabled={disabled || busy} onClick={()=>confirm(p.id)}>确认此篇</Button>
    </div>)}
  </div>;
}

function Evidence({seed, reasons, tools}: {seed: Seed; reasons: Reason[]; tools: Props}) {
  const [lead,...others] = reasons;
  const render = (r: Reason) => <div className="pr-proof">
    <span className={isClue(r.kind) ? 'pr-clue' : ''}>{relationLabel(r)}</span>
    <p>{r.detail}</p>
    {(r.examples ?? (r.proof ? [r.proof] : [])).map((s,i) =>
      <button type="button" key={i} className="kg-text" title={s.excerpt} onClick={() => tools.onPreview(s)}>
        {s.filename}{s.page_index != null && ' · 第 ' + (s.page_index+1) + ' 页'} ↗
      </button>)}
    {!!r.ids?.length && <div className="kg-actions">{r.ids.map((id,i) =>
      <a key={id} href={'https://openalex.org/'+id} target="_blank" rel="noreferrer">
        {r.kind === 'shared' ? '文献 '+(i+1) : 'OpenAlex 记录'} ↗</a>)}</div>}
  </div>;
  return <section className="pr-evidence">
    <strong>{shortName(seed)}</strong>
    {render(lead)}
    {!!others.length && <details><summary>其余 {others.length} 条依据</summary>
      {others.map((r,i) => <div key={i}>{render(r)}</div>)}</details>}
  </section>;
}

function CandidateCards({items, current, select}: {
  items: Candidate[]; current: Candidate; select: (id:string)=>void;
}) {
  return <div className="pr-targets">
    {items.map(p => <button key={p.id} type="button" onClick={() => select(p.id)}
      className="pr-choice" aria-pressed={p.id === current.id} title={p.title}>
      <b>{p.title}</b>
      <small>{[p.year, ...cardLabels(p.relations)].filter(Boolean).join(' · ')}</small>
    </button>)}
  </div>;
}

function CitationConnections({seeds, items, current, select}: {
  seeds: Seed[]; items: Candidate[]; current: Candidate; select: (id:string)=>void;
}) {
  const row = items.findIndex(p => p.id === current.id);
  const endY = (row+.5)*100/items.length;
  const rows = Math.max(seeds.length, items.length);
  const branches = seeds.map((seed,i) => {
    const kinds = new Set(current.relations.filter(r => r.seed_id === seed.id && !isClue(r.kind)).map(r=>r.kind));
    const outgoing = kinds.has('reference');
    const incoming = kinds.has('cited');
    const labels = [outgoing && '引用了右侧论文', incoming && '被右侧论文引用', kinds.has('shared') && '有共同参考文献'];
    return {seed, outgoing, incoming, label: labels.filter(Boolean).join(' · '), y:(i+.5)*100/seeds.length};
  });
  return <div className="pr-map" style={{'--pr-rows': rows} as React.CSSProperties}>
    <div className="pr-origin">
      {branches.map(({seed,label}) => <div key={seed.id} className={'pr-seed'+(label ? ' pr-on' : '')} title={seed.title}>
        <b>{shortName(seed)}</b><small>{label || '未查到当前关系'}</small>
      </div>)}
    </div>
    <div className="pr-wires" aria-hidden="true">
      <svg viewBox="0 0 100 100" preserveAspectRatio="none">
        {branches.map(({seed,label,y,outgoing,incoming}) => label ?
          <path key={seed.id} d={'M0 '+y+' C50 '+y+' 50 '+endY+' 100 '+endY} fill="none"
            strokeDasharray={outgoing || incoming ? undefined : '5 4'} vectorEffect="non-scaling-stroke"/> : null)}
      </svg>
      {branches.map(({seed,incoming,y})=>incoming && <i className="pr-left" key={seed.id} style={{top:y+'%'}}/>)}
      {branches.some(b=>b.outgoing) && <i className="pr-right" style={{top:endY+'%'}}/>}
    </div>
    <CandidateCards items={items} current={current} select={select}/>
  </div>;
}

export default function PaperRelations({model, tools}: {model: Model; tools: Props}) {
  const papers = useMemo(() => [...model.papers.values()], [model]);
  const [ids, setIds] = useState(() => {
    const selected = tools.selectedIds.filter(id => model.papers.has(id));
    return selected.length ? selected.slice(0,6) : papers.slice(0,6).map(p=>p.id);
  });
  const [query, setQuery] = useState('');
  const [plan, setPlan] = useState<Plan>();
  const [pages, setPages] = useState<Page[]>([]);
  const selectedPapers = useMemo(()=>papers.filter(p=>ids.includes(p.id)),[papers,ids]);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [submitted, setSubmitted] = useState<string[]>([]);
  const pending = useRef<AbortController | null>(null);
  useEffect(() => () => pending.current?.abort(), []);
  const current = pages.at(-1);
  const online = current?.result;
  const state = current ?? firstPage;
  const seeds = online?.seeds ?? [];
  const visibleSeeds = seeds.filter(s => !state.group || online?.groups.some(g=>g.ids[0] === state.group && g.ids.includes(s.id)));
  const shownIds = visibleSeeds.map(s=>s.id);
  const sourceItems = online?.candidates ?? [];
  const requested = filteredResults(sourceItems, shownIds, state.filter);
  const all = state.filter === 'all' ? requested : filteredResults(sourceItems, shownIds, 'all');
  // Searches may yield only leads, or a retry may remove a previously active tab.
  const category = requested.length ? state.filter : all.length ? 'all' : 'clues';
  const items = requested.length ? requested : all.length ? all : filteredResults(sourceItems, shownIds, 'clues');
  const page = Math.min(state.page, Math.max(0,Math.ceil(items.length/6)-1));
  const displayed = items.slice(page*6, page*6+6);
  const choice = displayed.find(p=>p.id === state.selection) ?? displayed[0];
  const missing = seeds.filter(s => online && !s.work_id);
  const change = (patch: Partial<typeof firstPage>) => {
    setPages(prev=>{
      const active = prev.at(-1);
      return active ? [...prev.slice(0,-1),{...active,...patch}] : prev;
    });
  };
  const editSeeds = (next:string[]) => {
    cancel(); setIds(next); setPages([]); setError(''); setPlan(undefined);
  };
  function cancel() {
    pending.current?.abort(); pending.current = null; setBusy('');
  }
  async function run(data: Query, mode: 'plan'|'expand'|'retry') {
    if (pending.current) return;
    const ctl = new AbortController();
    pending.current = ctl;
    setBusy(mode === 'plan' ? '正在整理种子论文…' : '正在匹配题录、查询参考与被引文献…');
    setError('');
    const timer = window.setTimeout(()=>ctl.abort(), 55000);
    try {
      if (mode === 'plan') {
        const p = await request<Plan>('plan',data,ctl.signal);
        if (!ctl.signal.aborted) setPlan(p);
      } else {
        setPlan(undefined);
        const result = await request<Expansion>('expand', data, ctl.signal);
        if (!ctl.signal.aborted) setPages(prev => [
          ...(mode === 'retry' ? prev.slice(0,-1) : prev).slice(-11),
          {...(mode === 'retry' ? prev.at(-1) ?? firstPage : firstPage), query:data,result}]);
      }
    } catch (e) {
      if (pending.current === ctl) setError(ctl.signal.aborted ? '联网查询超时，原结果已保留。' :
        e instanceof TypeError ? '本地服务连接失败。' : e instanceof Error ? e.message : '查询失败。');
    } finally {
      window.clearTimeout(timer);
      if (pending.current === ctl) { pending.current = null; setBusy(''); }
    }
  }
  const localQuery = {document_ids:selectedPapers.map(p=>p.id),query:query.trim()};
  const back = () => {setPages(p=>p.slice(0,-1));setError('');};
  return <section className="pr-root" aria-label="论文引用关系">
    <div className="pr-toolbar">
      <div className="pr-line"><h3>论文引用关系</h3>
        <span className="kg-muted">选择 1–6 篇论文，联网前可核对检索范围</span>
      </div>
      <div className="pr-inputs">
        <Select mode="multiple" aria-label="选择种子论文" placeholder="选择库内种子论文" maxCount={6} allowClear
          value={localQuery.document_ids} maxTagCount="responsive" showSearch={{optionFilterProp:'search'}}
          onChange={editSeeds} disabled={!!busy}
          options={papers.map(p=>({value:p.id,label:paperName(p),title:p.title,search:p.title+' '+p.filename+' '+p.doi}))}/>
        <Input placeholder="联网关键词（可选）" aria-label="研究方向或关键词" allowClear maxLength={140}
          value={query} onChange={e=>setQuery(e.target.value)} disabled={!!busy}/>
        <Button type="primary" disabled={!selectedPapers.length || !!busy} onClick={()=>void run(localQuery,'plan')}>联网发现 ↗</Button>
      </div>
      {online && <div className="pr-line">
        <button className="kg-text" disabled={!!busy} onClick={()=>{setPages([]);setError('');}}>库内关系</button>
        <span className="kg-muted">/</span><b>OpenAlex · {pages.length === 1 ? '库外候选' : '第 '+pages.length+' 层'}</b>
          {current?.query.external_id && <span className="pr-trail" title={seeds[0]?.title}>{seeds[0]?.title}</span>}
          <button className="kg-text" disabled={!!busy} onClick={back}>← 上一步</button>
          <button className="kg-text" disabled={!!busy} onClick={()=>void run(current!.query,'retry')}>重试检索</button>
      </div>}
      {!!busy && <div className="pr-line" role="status"><span className="pr-spinner"/>{busy}
        <button className="kg-text" onClick={cancel}>取消</button></div>}
      {error && <p role="alert" className="rs-warning">{error}</p>}
      {!!online?.warnings.length && <details className="pr-warning"><summary>部分来源暂不可用，已保留成功结果</summary>
        {online.warnings.map(text=><p key={text}>{text}</p>)}</details>}
      {!!missing.length && <details className="pr-warning"><summary>{missing.length} 篇种子未匹配到唯一题录，暂用本地证据或主题线索 · 可核对 DOI 或编号</summary>
        {missing.map(s=><IdentifySeed key={s.id} seed={s} disabled={!!busy}
          confirm={id=>void run({...current!.query,confirmed:{...current!.query.confirmed,[s.id]:id}},'retry')}/>)}
      </details>}
      {online && online.groups.length > 1 && <div className="pr-line">
        <span>研究方向</span>{[{name:'全部',ids:['']}, ...online.groups].map(g=>
          <button className="rs-tag" key={g.ids[0]} aria-pressed={state.group===g.ids[0]}
            onClick={()=>change({...firstPage,group:g.ids[0]})}>{g.name}</button>)}</div>}
    </div>
    {!online ? <CitationAtlas papers={selectedPapers} tools={tools}/> :
    <div className="pr-main">
      <div className="pr-graph">
        <div className="pr-tabs">{tabs.map(([id,name])=>{
          const count=filteredResults(sourceItems,shownIds,id).length;
          return <button key={id} type="button" disabled={!count}
            aria-pressed={category===id} onClick={()=>change({filter:id,selection:'',page:0})}>{name} {count}</button>;
        })}</div>
        {choice ? <>
          {category === 'clues' ? <>
            <p className="pr-explain">这些候选只有主题、基准或方法线索，尚无可核对的引用关系。</p>
            <CandidateCards items={displayed} current={choice} select={selection=>change({selection})}/>
          </> : <>
            <div className="pr-head"><span>种子论文 · {visibleSeeds.length}</span><span>库外候选 · {items.length}</span></div>
            <CitationConnections seeds={visibleSeeds} items={displayed} current={choice} select={selection=>change({selection})}/>
          </>}
          <div className="pr-line pr-legend">
            {category !== 'clues' && <span>箭头指向被引用的论文，虚线表示仅有共同参考文献</span>}
            {items.length>6 && <div className="kg-actions">
              <button className="kg-text" disabled={!page} onClick={()=>change({page:page-1,selection:''})}>上一页</button>
              {page+1} / {Math.ceil(items.length/6)}
              <button className="kg-text" disabled={page+1>=Math.ceil(items.length/6)} onClick={()=>change({page:page+1,selection:''})}>下一页</button>
            </div>}</div>
        </> : <div className="pr-empty">暂无可核对的候选。可以调整关键词或稍后重试。</div>}
      </div>
      <aside className="pr-aside" aria-label="关联依据" key={choice?.id}>
        {!choice ? <><h4>种子论文</h4>{visibleSeeds.map(s=><p key={s.id}>{s.title}</p>)}</> :
        <>
          <h4>{choice.title}</h4>
          <p className="kg-muted">{byline(choice)}</p>
          <div className="pr-line">
            <span className="pr-source">{choice.can_download ? '开放全文' : choice.abstract ? '有摘要' : '仅题录'}</span>
            <a target="_blank" href={choice.source_url} rel="noreferrer">论文来源 ↗</a>
          </div>
          {choice.abstract && <details><summary>查看摘要</summary><p>{choice.abstract}</p></details>}
          {submitted.includes(choice.id) ? <p role="status">已提交入库，可在知识库查看进度。</p> :
            <OnlinePaperActions key={choice.id} disabled={!!busy} paper={choice} onImported={()=>setSubmitted(prev=>[...prev,choice.id])}/>}
          <Button size="small" disabled={!!busy} onClick={()=>void run({external_id:choice.id},'expand')}>设为新种子，继续探索 →</Button>
          <div className="pr-why">{category === 'clues' ? '检索线索' : '引用依据'}</div>
          {visibleSeeds.map(seed=>{
            const reasons=choice.relations.filter(r=>r.seed_id===seed.id);
            return reasons.length ? <Evidence key={seed.id} seed={seed} reasons={reasons} tools={tools}/> : null;
          })}
          {!!choice.supplementary.length && <details className="pr-supplement">
            <summary>其他检索线索 · 不参与连线</summary>
            {visibleSeeds.map(seed=>{
              const reasons=choice.supplementary.filter(r=>r.seed_id===seed.id);
              return reasons.length ? <Evidence key={seed.id} seed={seed} reasons={reasons} tools={tools}/> : null;
            })}
          </details>}
        </>}
      </aside>
    </div>}
    <Modal title="确认联网检索范围" open={!!plan} onCancel={()=>setPlan(undefined)}
      okText="开始检索" cancelText="返回修改" onOk={()=>plan && void run({...localQuery,plan_token:plan.token},'expand')}>
      <div className="pr-plan">
        <p>将使用 OpenAlex 匿名查询，不调用大模型。只发送下列题录、检索词和公开作品编号，不发送正文、笔记或聊天记录。</p>
        {plan?.seeds.map(s=><div key={s.id}><b>{s.title}</b>{s.doi && <p>{s.doi}</p>}</div>)}
        <p>检索词 {plan?.queries.join('、')}</p>
        {!!plan?.reference_dois.length && <details><summary>参考文献 DOI · {plan.reference_dois.length} 条</summary>
          {plan.reference_dois.map(doi=><p key={doi}>{doi}</p>)}</details>}
      </div>
    </Modal>
  </section>;
}
