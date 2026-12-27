import { useEffect, useState } from 'react';
import { Button, Input, Select } from 'antd';
import { API_BASE_URL, type Document, type Source } from '../services/api';
import { researchError } from '../services/research';
import KnowledgeGraph from './KnowledgeGraph';
import type { Network } from './graphModel';
import PaperRecommendations from './PaperRecommendations';
import type { Suggestions } from './recommendationModel';
import './research-discovery.css';

type Mode = 'graph' | 'recommendations';
export interface Props {
  libraryRefresh?: number;
  library?: Document[];
  onAnalyze: (mode: 'compare' | 'review' | 'gaps', ids: string[], topic?: string) => void;
  mode: Mode;
  onOpen: (id: string) => void;
  selectedIds: string[];
  onSelect: (id: string) => void;
  onPreview: (source: Source) => void;
  onSearchOnline: (query: string) => void;
}

const interestKey = 'nexusmind.discovery.interests.v1';

export default function ResearchDiscovery(props: Props) {
  const { mode } = props;
  const [interests, setInterests] = useState(() => {
    try { return (localStorage.getItem(interestKey) ?? '').slice(0, 320); } catch { return ''; }
  });
  const [draft, setDraft] = useState(interests);
  const [chosen, setChosen] = useState<string>();
  const seed = props.library?.find(doc=>doc.id===chosen);
  function applyInterest(value:string) {
    const clean=value.trim().slice(0,320);
    setDraft(clean);
    setInterests(clean);
    try { localStorage.setItem(interestKey,clean); } catch { /* Storage can be disabled. */ }
  }
  const [reload, setReload] = useState(0);
  const [response, setResponse] = useState<{ key: string; data?: Network | Suggestions; error?: string }>();
  const request = JSON.stringify({
    mode, interests: mode === 'recommendations' ? interests : '',
    document_ids: null, seed_id: mode === 'recommendations' ? seed?.id : undefined,
  });
  const requestKey = request + ':' + reload;

  useEffect(() => {
    const controller = new AbortController();
    fetch(API_BASE_URL + '/research/discovery', {
      method: 'POST', body: request, signal: controller.signal, headers: { 'Content-Type': 'application/json' },
    }).then(async res => {
      const body = await res.json().catch(() => null);
      if (!res.ok || !body) throw researchError(res.status, body?.detail);
      if (!controller.signal.aborted) setResponse({ key: requestKey, data: body });
    }).catch(error => {
      if (!controller.signal.aborted) setResponse({ key: requestKey, error: error.message || '请求失败' });
    });
    return () => controller.abort();
  }, [request, requestKey, props.libraryRefresh]);

  const active = response?.key === requestKey ? response : undefined;
  return <>
    {mode === 'recommendations' && <form className="rs-surface rd-search" onSubmit={e => {
      e.preventDefault();
      applyInterest(draft);
      setReload(v => v+1);
    }}>
      <div className="rd-field">
        <label htmlFor="rd-interest">研究兴趣</label>
        <Input id="rd-interest" placeholder="关键词用逗号分隔，如图像分割、MRI"
          maxLength={320} allowClear value={draft} onChange={e => setDraft(e.target.value)} />
      </div>
      <div className="rd-field">
        <label htmlFor="rd-seed">起点论文（可选）</label>
        <Select id="rd-seed" allowClear showSearch={{optionFilterProp:'label'}} placeholder="自动参考最近阅读与收藏"
          value={seed?.id} onChange={id=>{setChosen(id);applyInterest(draft)}} notFoundContent="暂无可检索论文"
          options={props.library?.map(d=>({value:d.id,label:d.metadata.filename +
            (d.metadata.title ? ' · '+String(d.metadata.title) : '')}))}/>
      </div>
      <Button type="primary" htmlType="submit">更新推荐</Button>
      <Button htmlType="button" onClick={()=>props.onSearchOnline(draft.trim() ||
        (seed ? String(seed.metadata.title || seed.metadata.filename.replace(/\.pdf$/i,'')) :
          (active?.data && 'profile' in active.data ? active.data.profile.slice(0,2).join(' ') : '')))}>联网找论文 ↗</Button>
      <p className="rd-muted">选择起点论文后，在「追溯参考」查看它引用的文献，在「后续引用」查找引用它的论文。两项均支持联网补全。</p>
    </form>}
    {!active ? <p role="status">正在分析文献关联…</p> : active.error ?
      <p role="alert">读取失败。{active.error} <Button size="small" onClick={() => setReload(r => r + 1)}>重试</Button></p> :
      active.data && <>
        {active.data.available > active.data.papers.length &&
          <p className="rs-warning">共 {active.data.available} 篇可检索文献，本次{mode==='recommendations'?'按指定文献、题名与标签匹配、收藏和访问记录选取':'优先选取收藏和近期访问的'} {active.data.papers.length} 篇。</p>}
        {'edges' in active.data ? <KnowledgeGraph tools={props} result={active.data} refresh={() => setReload(v => v + 1)} /> :
          <PaperRecommendations result={active.data} tools={props} interests={interests} seedId={seed?.id}
            onInterest={applyInterest}/>}
      </>}
  </>;
}
