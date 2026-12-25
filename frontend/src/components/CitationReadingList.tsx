import { useEffect, useMemo, useRef, useState } from 'react';
import { Button, Input, Pagination } from 'antd';
import { API_BASE_URL } from '../services/api';
import { paperName, type Paper } from './graphModel';
import type { Props } from './ResearchDiscovery';
import type { Suggestions } from './recommendationModel';
import { PaperSearchDialog } from './OnlinePaperSearch';
import { combineCitations, citationQuery, type CitationPage, type Direction } from './citationModel';

const pageSize=15;
async function fetchList(seed:Paper, direction:Direction, online:boolean, page:number,
  controller:AbortController, expected?:string):Promise<CitationPage> {
  const timeout=window.setTimeout(()=>controller.abort('timeout'),35000);
  try {
    const response=await fetch(API_BASE_URL+'/research/discovery/citations',{
      method:'POST',signal:controller.signal,headers:{'Content-Type':'application/json'},
      body:JSON.stringify({seed_id:seed.id,version_id:seed.version_id,direction,online,page,expected_id:expected}),
    });
    const body=await response.json().catch(()=>null);
    if (response.status===404) throw new Error('当前后端没有引用检索接口，请切换到新版后端并刷新。');
    if (!response.ok || !Array.isArray(body?.items)) throw new Error(
      typeof body?.detail==='string'?body.detail:'题录服务暂不可用，请稍后重试。');
    return body;
  } catch (error) {
    if (controller.signal.reason==='timeout') throw new Error('题录检索超时，已保留当前列表。');
    if (error instanceof TypeError) throw new Error('无法连接题录服务，请检查本机后端。');
    throw error;
  } finally {window.clearTimeout(timeout)}
}

export default function CitationReadingList({seed,direction,result,tools}:{
  seed:Paper;direction:Direction;result:Suggestions;tools:Props;
}) {
  const refs=direction==='references';
  const [pdf,setPdf]=useState<CitationPage>();
  const [pdfError,setPdfError]=useState('');
  const [online,setOnline]=useState<CitationPage>();
  const [error,setError]=useState('');
  const [busy,setBusy]=useState(false);
  const [query,setQuery]=useState('');
  const [current,setCurrent]=useState(1);
  const [lookup,setLookup]=useState<{query:string;doi:string}>();
  const pending=useRef<AbortController|null>(null);
  const list=useRef<HTMLDivElement>(null);

  useEffect(()=>{
    const c=new AbortController();
    if (refs) {
      fetchList(seed,direction,false,1,c).then(data=>{if (!c.signal.aborted) setPdf(data)})
        .catch(e=>{if (c.signal.reason!=='unmount') setPdfError(e.message)});
    }
    return ()=>{c.abort('unmount');pending.current?.abort('unmount')};
  },[seed,direction,refs]);

  async function load(page=1) {
    if (pending.current) return;
    const c=new AbortController();
    pending.current=c;
    setBusy(true);
    setError('');
    try {
      const data=await fetchList(seed,direction,true,page,c,page>1?online?.seed?.work_id:undefined);
      if (c.signal.aborted) return;
      setOnline(page>1 && online ? {...data,items:[...online.items,...data.items]}:data);
      if (page===1) setCurrent(1);
    } catch(e) {
      if(c.signal.reason!=='unmount') setError(e instanceof Error?e.message:'联网查询失败，请稍后重试。');
    } finally {
      pending.current=null;
      setBusy(false);
    }
  }

  const all=useMemo(()=>combineCitations(seed,direction,result,pdf?.items||[],online?.items||[],tools.library),
    [seed,direction,result,pdf,online,tools.library]);
  const key=query.trim().toLowerCase();
  const rows=key?all.filter(r=>[r.title,r.doi,r.year].join(' ').toLowerCase().includes(key)):all;
  const start=(current-1)*pageSize;
  const name=paperName(seed);
  const more=online?.next_page;
  const searchingPDF=refs&&!pdf&&!pdfError;
  return <div className="rd-citations">
    <div className="rd-citation-head">
      <div>
        <h3>{refs?name+' 引用了哪些论文？':'哪些论文引用了 '+name+'？'}</h3>
        <p className="rd-muted">{refs?'先从文末参考文献提取题录。':'先显示知识库内有引用依据的论文。'}
          联网仅查询题名、DOI 或作品编号，按需查找全文。</p>
      </div>
      <Button type="primary" loading={busy} onClick={()=>void load(more || 1)}>
        {busy?'正在查询题录':more?'继续加载联网题录':online?'重新查询':refs?'联网补全参考文献':'联网查后续引用'}
      </Button>
    </div>
    <div className="rd-options" ref={list}>
      <p aria-live="polite">
        <strong>{key?'筛选出 '+rows.length+' / ':''}{all.length} 条题录</strong>
        {searchingPDF?' · 正在解析参考文献…':pdf?' · 原文提取 '+pdf.items.length+' 条':''}
        {online ? <> · OpenAlex 已获取 {online.items.length} / {online.total} 条
          {online.seed && <a className="rd-proof" href={'https://openalex.org/'+online.seed.work_id}
            target="_blank" rel="noreferrer" title={online.seed.title}> 核对起点 ↗</a>}</> : ' · 尚未联网补全'}
      </p>
      <Input size="small" allowClear aria-label="筛选当前题录" placeholder="筛选已加载的题名、DOI 或年份"
        value={query} onChange={e=>{setQuery(e.target.value);setCurrent(1)}}/>
    </div>
    {pdfError && <p className="rs-warning" role="alert">本地提取失败。{pdfError}</p>}
    {error && <p className="rs-warning" role="alert">{error} 当前列表已保留。</p>}
    {online && (online.truncated || (!more && online.total>online.items.length)) &&
      <p className="rd-caveat">{online.truncated?'匿名分页只能读取前 10,000 条记录。':
        '部分编号缺少可返回的题录，实际条数少于索引记录。'}</p>}
    {!rows.length && !searchingPDF && <div className="rd-none">
      <h3>{key?'已载入的题录中没有匹配项':busy?'正在查找论文…':online?'当前来源未找到可显示的题录':
        refs?'尚未提取到可用的参考条目':'库内暂未发现引用这篇论文的文献'}</h3>
      {key?<Button onClick={()=>{setQuery('');setCurrent(1)}}>清除筛选</Button>:
        <p>{!online?'可通过上方按钮查询库外文献。':'收录情况随论文版本和索引更新时间变化。'}</p>}
    </div>}
    {rows.slice(start,start+pageSize).map((r,i)=>{
      const text=citationQuery(r);
      const proof=r.proof;
      return <article className="rd-cite" key={r.work_id || r.doi || r.localId || start+i}>
        <span className="rd-number">{String(start+i+1).padStart(2,'0')}</span>
        <div>
          <h4>{r.title || r.doi || r.text || '未提供题名'}</h4>
          <div className="rd-meta">
            {r.year && <span>{r.year}</span>}
            {r.localId && <span className="rd-label">已入库</span>}
            {r.text && <span>参考文献{r.page?' · 第 '+r.page+' 页':''}</span>}
            {proof && <button className="rd-proof" onClick={()=>tools.onPreview(proof)}>引用依据 ↗</button>}
            {r.work_id && <a className="rd-proof" href={'https://openalex.org/'+r.work_id}
              target="_blank" rel="noreferrer">OpenAlex ↗</a>}
            {r.doi && <a className="rd-proof" href={'https://doi.org/'+r.doi}
              target="_blank" rel="noreferrer">DOI ↗</a>}
          </div>
          {r.text && (r.title||r.doi) && <details className="rd-more"><summary>查看原始条目</summary>{r.text}</details>}
        </div>
        <div className="rd-actions">
          {r.localId ? <Button size="small" onClick={()=>tools.onOpen(r.localId!)}>阅读原文</Button>:
            text?<Button size="small" onClick={()=>setLookup({query:text,doi:r.doi})}>查找全文 ↗</Button>:
            <Button size="small" onClick={()=>tools.onSearchOnline('')}>手动检索 ↗</Button>}
        </div>
      </article>;
    })}
    <div className="rd-citation-foot">
      <span>题录按 DOI 或题名去重。OpenAlex 限流时尝试 arXiv、Crossref 核对题名。</span>
      <Pagination size="small" hideOnSinglePage showSizeChanger={false} pageSize={pageSize} current={current}
        total={rows.length} onChange={n=>{setCurrent(n);list.current?.scrollIntoView({block:'nearest'})}}/>
      {more && <Button size="small" loading={busy} onClick={()=>void load(more)}>继续加载联网题录</Button>}
    </div>
    {lookup && <PaperSearchDialog initialQuery={lookup.query} expectedDoi={lookup.doi} autoSearch onClose={()=>setLookup(undefined)}/>}
  </div>;
}
