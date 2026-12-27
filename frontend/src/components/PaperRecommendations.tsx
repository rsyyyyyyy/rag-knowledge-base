import { useState } from 'react';
import CitationReadingList from './CitationReadingList';
import { Button, Checkbox, Select, message } from 'antd';
import type { Source } from '../services/api';
import { paperName, type Paper } from './graphModel';
import type { Props } from './ResearchDiscovery';
import { buildLists, mark, primaryReason, relationLabels, restoreFeedback, tabs, why,
  type Feedback, type Reason, type Row, type Suggestions, type Tab } from './recommendationModel';

const feedbackKey='nexusmind.discovery.reading.v1';
const size=8;
function startFeedback() {
  try { return restoreFeedback(localStorage.getItem(feedbackKey)); }
  catch { return restoreFeedback(null); }
}

function sourceLink(source:Source, name:string, tools:Props) {
  const page=source.page_index;
  return <button type="button" className="rd-proof" title={source.filename+'\n'+source.excerpt}
    key={source.id+':'+source.chunk_id} onClick={()=>tools.onPreview(source)}>
    {name}{page==null?' · 片段':' · 第 '+(page+1)+' 页'} ↗
  </button>;
}

function ReasonLine({reason,papers,tools}: {reason:Reason; papers: Map<string,Paper>; tools:Props}) {
  const origin=reason.origin && papers.get(reason.origin);
  return <div className="rd-reason">
    <span>{why(reason,origin?paperName(origin):'关联论文')}</span>
    {reason.proofs.map(proof=>sourceLink(proof,papers.has(proof.id) ? paperName(papers.get(proof.id)!) : proof.filename,tools))}
  </div>;
}

type CardProps = {row:Row; index:number; tab:Tab; papers:Map<string,Paper>; tools:Props;
  saved:boolean; markPaper:(key:keyof Feedback,id:string)=>void; interests:string; seedId?:string};

function ReadingCard({row:{item,paper},index,tab,papers,tools,saved,markPaper,interests,seedId}:CardProps) {
  const {id}=paper;
  const first=primaryReason(item,tab);
  const more=(item?.signals || []).filter(s=>s!==first);
  const partnerId=first?.origin || more.find(r=>r.origin)?.origin;
  const partner=partnerId && papers.get(partnerId);
  const comparison = interests || (first?.kind==='dataset'?'在 '+first.label+' 上的评估方案与结果差异':
    first?.kind==='method'?first.label+' 的使用方式与实验效果':'');
  const selected=tools.selectedIds.includes(id);
  const hidden=tab==='hidden';
  const text=paper.authors.slice(0,2).join('、')+(paper.authors.length>2?' 等':'');
  const question=item?.question;
  const additional=first?.kind==='interest' ? more.find(s=>s.label!==first.label) : undefined;
  const remaining=more.filter(s=>s!==additional);
  return <article className="rd-card">
    <div className="rd-number" aria-hidden>{String(index+1).padStart(2,'0')}</div>
    <div className="rd-main">
      <div className="rd-meta">
        <span className={'rd-state'+(paper.read?' read':'')}>{paper.read?'已读':'未读'}</span>
        {first && <span className="rd-label">{relationLabels[first.kind]}</span>}
        {additional && <span className="rd-label">{relationLabels[additional.kind]}</span>}
        {paper.year && <span>{paper.year}</span>}
        {text && <span>{text}</span>}
        {paper.favorite && <span>已收藏</span>}
      </div>
      <h3><button type="button" onClick={()=>tools.onOpen(id)}>{paper.title}</button></h3>
      {question && <div className="rd-question"><strong>研究问题</strong>
        <small> · {item?.question_origin === 'explicit' ? '原文转述' :
          item?.question_origin === 'local' ? '规则归纳，待核实' : '归纳内容，待核实'} </small>{question}
        {item?.question_proof && sourceLink(item.question_proof,'看原文',tools)}
      </div>}
      {first && <ReasonLine reason={first} papers={papers} tools={tools}/>}
      {additional && <ReasonLine reason={additional} papers={papers} tools={tools}/>}
      {!first && item?.reasons[0] && <p className="rd-muted">{item.reasons[0]}</p>}
      {remaining.length>0 && <details className="rd-more">
        <summary>其余 {remaining.length} 条依据</summary>
        {remaining.map(r=><ReasonLine key={r.kind} reason={r} papers={papers} tools={tools}/>)}
      </details>}
    </div>
    <div className="rd-actions">
      <Button size="small" type="primary" onClick={()=>tools.onOpen(id)}>阅读原文</Button>
      {hidden ? <Button size="small" onClick={()=>markPaper('hidden',id)}>恢复推荐</Button> : <>
        <Button size="small" onClick={()=>markPaper('saved',id)} aria-pressed={saved}>{saved?'移出稍后读':'稍后读'}</Button>
        <Button size="small" onClick={()=>tools.onSelect(id)} aria-pressed={selected}>
          {selected?'移出对比':'加入对比'}
        </Button>
        {partner && seedId && <button type="button" className="rd-proof" title={'选择本篇和 '+partner.title+' 并打开论文对比'}
          onClick={()=>tools.onAnalyze('compare',[partner.id,id],comparison)}>与起点对比 ↗</button>}
        <button type="button" className="rd-hide" onClick={()=>markPaper('hidden',id)}
          title="从当前浏览器的推荐和稍后读清单移除，可以在已隐藏中恢复">不感兴趣</button>
      </>}
    </div>
  </article>;
}

export default function PaperRecommendations({result,tools,interests,onInterest,seedId}:{
  result:Suggestions; tools:Props; interests:string; onInterest:(value:string)=>void; seedId?:string;
}) {
  const [feedback,setFeedback]=useState(startFeedback);
  const [tab,setTab]=useState<Tab>('focus');
  const [visited,setVisited]=useState<Partial<Record<Tab,boolean>>>({});
  const [unread,setUnread]=useState(false);
  const [order,setOrder]=useState<'rank'|'new'|'old'>('rank');
  const [limit,setLimit]=useState(size);
  const {papers,lists}=buildLists(result,feedback,interests,seedId,tools.library);
  const seed=seedId && papers.get(seedId);
  const legacy=result.recommendations.some(r=>!r.signals);
  const visible=(list:Row[])=>unread?list.filter(r=>!r.paper.read):list;
  const rows=visible(lists[tab]).slice();
  if (order!=='rank') {
    rows.sort(({paper:a},{paper:b})=>{
      if (!a.year||!b.year) return Number(!a.year)-Number(!b.year);
      return order==='new'?b.year-a.year:a.year-b.year;
    });
  }
  function setView(next:Tab) {
    setTab(next);
    setVisited(old=>({...old,[next]:true}));
    setLimit(size);
  }
  function markPaper(key:keyof Feedback,id:string) {
    const next=mark(feedback,key,id);
    setFeedback(next);
    try { localStorage.setItem(feedbackKey,JSON.stringify(next)); }
    catch { message.warning('浏览器存储不可用，清单只在本页有效。'); }
  }
  const exploring=seed && (tab==='foundation'||tab==='followup');
  const queued=tab==='saved'||tab==='hidden';
  const filtered=unread && lists[tab].length>0 && !rows.length;
  return <section aria-label="推荐结果" className="rd-reading">
    <div className="rd-summary">
      <div>{seed?'以 '+paperName(seed)+' 为起点': '参考 '+result.recent+' 篇近期阅读和 '+result.favorites+' 篇收藏'}
        {interests && <> · 研究兴趣 <strong>{interests}</strong></>}
        {interests && <button type="button" className="rd-proof" onClick={()=>onInterest('')}>清除兴趣</button>}
      </div>
      {!!result.profile.length && <div className="rd-chips"><span>快捷兴趣</span>
        {result.profile.map(t=><button type="button" className="rs-tag" key={t} onClick={()=>onInterest(t)}>{t}</button>)}
      </div>}
    </div>
    {legacy && <p className="rs-warning">当前后端尚未加载新版推荐，无法识别起点论文。请重启项目后端后刷新本页。</p>}
    <div className="rd-panel rs-surface">
      <div className="rd-tabs" aria-label="阅读目标">
        {(Object.keys(tabs) as Tab[]).map(key=><button type="button" key={key} aria-pressed={tab===key}
          onClick={()=>setView(key)}>{tabs[key]} {seed && (key==='foundation'||key==='followup') ?
            <span aria-label="支持联网查询">↗</span> : <span>{visible(lists[key]).length}</span>}</button>)}
      </div>
      {seed && (['foundation','followup'] as const).map(key=>visited[key] &&
        <div key={key+seed.id+seed.version_id} hidden={tab!==key}>
          <CitationReadingList seed={seed} direction={key==='foundation'?'references':'citations'}
            result={result} tools={tools}/>
        </div>)}
      {!exploring && <>
      {!seed && (tab==='foundation'||tab==='followup') &&
        <p className="rd-caveat">选择上方的「起点论文」，即可查看参考条目或联网查询库外引用。</p>}
      <div className="rd-options">
        <p className="rd-muted">{tab==='focus'?(interests?'仅展示兴趣相关论文，未读优先':'综合原文关联推荐，未读优先'):
          tab==='foundation'?(seed?paperName(seed)+' 引用过的论文':'近期阅读或收藏的论文引用过的文献'):
          tab==='followup'?(seed?'引用了 '+paperName(seed)+' 的论文':'引用了近期阅读或收藏论文的文献'):
          tab==='dataset'||tab==='method'?'两篇论文均有使用依据，点击页码核对':
          queued?'保存在此浏览器':'包含当前兴趣之外的延伸文献和关键词线索'} · {rows.length} 篇</p>
        <Checkbox checked={unread} onChange={e=>{setUnread(e.target.checked);setLimit(size)}}>仅看未读</Checkbox>
        <Select size="small" aria-label="排序方式" value={order} onChange={v=>{setOrder(v);setLimit(size)}}
          options={[{label:queued?'添加顺序':'推荐顺序',value:'rank'},{label:'最新发表',value:'new'},{label:'最早发表',value:'old'}]}/>
      </div>
      {!rows.length && <div className="rd-none">
        <h3>{filtered?'这个分类中的论文已经读过了':tab==='saved'?'稍后读清单为空':tab==='hidden'?'暂无隐藏的论文':
          !papers.size?'还没有可检索的论文':tab==='focus'&&interests?'没有匹配当前兴趣的论文':'当前范围内暂无此类关联'}</h3>
        {filtered?<Button onClick={()=>setUnread(false)}>显示已读论文</Button>:
          queued?<Button onClick={()=>setView('focus')}>返回优先阅读</Button>:<>
            <p>试试修改研究兴趣、选择一篇起点论文，或核对检索词后联网查找。</p>
            {tab!=='all' && lists.all.length>0 && <Button onClick={()=>setView('all')}>查看全部关联</Button>}
          </>}
      </div>}
      {rows.slice(0,limit).map((row,index)=><ReadingCard key={row.paper.id} index={index} row={row} tab={tab}
        saved={feedback.saved.includes(row.paper.id)} markPaper={markPaper} tools={tools}
        papers={papers} interests={interests} seedId={seedId}/>)}
      {rows.length>limit && <div className="rd-load"><Button onClick={()=>setLimit(limit+size)}>继续显示 {Math.min(size,rows.length-limit)} 篇</Button></div>}
      </>}
    </div>
  </section>;
}
