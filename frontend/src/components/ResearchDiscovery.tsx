import { useEffect, useState } from 'react';
import { Button, Input } from 'antd';
import { API_BASE_URL, type Source } from '../services/api';
import { researchError } from '../services/research';
import KnowledgeGraph from './KnowledgeGraph';
import type { Network, Paper } from './graphModel';
import './research-discovery.css';

type Mode = 'graph' | 'recommendations';
export interface Props {
  onAnalyze: (mode: 'compare' | 'review' | 'gaps', ids: string[], topic?: string) => void;
  mode: Mode;
  onOpen: (id: string) => void;
  selectedIds: string[];
  onSelect: (id: string) => void;
  onPreview: (source: Source) => void;
  onSearchOnline: (query: string) => void;
}

interface Library {
  papers: Paper[]; available: number;
}

interface Suggestions extends Library {
  recommendations: { id: string; reasons: string[] }[];
  favorites: number; recent: number; profile: string[];
}

const interestKey = 'nexusmind.discovery.interests.v1';

function Actions({ paper, tools }: { paper: Paper; tools: Props }) {
  const selected = tools.selectedIds.includes(paper.id);
  return <div className="mt-3 flex flex-wrap gap-2">
    <Button size="small" type="primary" onClick={() => tools.onOpen(paper.id)}>阅读原文</Button>
    <Button size="small" onClick={() => tools.onSelect(paper.id)} aria-pressed={selected}>
      {selected ? '移出对比' : '加入对比'}
    </Button>
  </div>;
}

function Byline({ paper }: { paper: Paper }) {
  return <p className="rd-muted mt-1 text-xs leading-5">
    {[paper.year, paper.authors.slice(0, 3).join('、') + (paper.authors.length > 3 ? ' 等' : ''),
      paper.favorite ? '已收藏' : paper.read ? '已阅读' : ''].filter(Boolean).join(' · ')}
  </p>;
}

function Recommendations({ result, tools, interests }: {
  result: Suggestions; tools: Props; interests: string;
}) {
  const { profile, recommendations, papers } = result;
  const byId = new Map(papers.map(p => [p.id, p]));
  const suggested = interests || profile.slice(0, 3).join(' ');
  return <section aria-label="推荐结果">
    <div className="rs-surface">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="rd-muted text-sm">参考 {result.recent} 篇近期阅读、{result.favorites} 篇收藏和已保存兴趣，优先推荐未读文献。</p>
        <Button onClick={() => tools.onSearchOnline(suggested)}>
          {suggested ? '按兴趣联网找论文 ↗' : '联网找论文 ↗'}
        </Button>
      </div>
      {!!profile.length && <div className="mt-3 flex flex-wrap items-center gap-2">
        <span className="rd-muted text-xs">从阅读和收藏中提取</span>
        {profile.map(t => <button key={t} className="rs-tag" title="按此主题联网查找" onClick={() => tools.onSearchOnline(t)}>{t} ↗</button>)}
      </div>}
    </div>
    {!recommendations.length ? <div className="rs-empty mt-4">
      <h3>{papers.length ? '暂未找到匹配的库内文献' : '还没有可检索的文献'}</h3>
      <p>试试论文中的关键词，或在知识库中收藏几篇感兴趣的文献。也可以按兴趣联网查找。</p>
    </div> : <div className="rd-results mt-4">
      {recommendations.map(({ id, reasons }) => {
        const paper = byId.get(id)!;
        return <article className="rs-surface flex flex-col" key={id}>
          <button onClick={() => tools.onOpen(id)} className="text-left text-sm font-semibold leading-6 hover:underline">
            {paper.title}
          </button>
          <Byline paper={paper} />
          <ul className="rd-muted mt-3 flex-1 space-y-1 text-xs leading-5">
            {reasons.map((reason, i) => <li key={i}>{reason}</li>)}
          </ul>
          <Actions paper={paper} tools={tools} />
        </article>;
      })}
    </div>}
  </section>;
}

export default function ResearchDiscovery(props: Props) {
  const { mode } = props;
  const [interests, setInterests] = useState(() => {
    try { return (localStorage.getItem(interestKey) ?? '').slice(0, 320); } catch { return ''; }
  });
  const [draft, setDraft] = useState(interests);
  const [reload, setReload] = useState(0);
  const [response, setResponse] = useState<{ key: string; data?: Network | Suggestions; error?: string }>();
  const request = JSON.stringify({
    mode, interests: mode === 'recommendations' ? interests : '',
    document_ids: null,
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
  }, [request, requestKey]);

  const active = response?.key === requestKey ? response : undefined;
  return <>
    {mode === 'recommendations' && <form className="mb-4 flex flex-wrap items-center gap-2" onSubmit={e => {
      e.preventDefault();
      try { localStorage.setItem(interestKey, draft.trim()); } catch { /* Storage can be disabled. */ }
      setInterests(draft.trim());
      setReload(v => v + 1);
    }}>
      <label className="text-sm font-medium" htmlFor="rd-interest">研究兴趣</label>
      <Input id="rd-interest" style={{ flex: '1 1 260px' }} placeholder="填写论文关键词，如工作记忆、wearable、RAG"
        maxLength={320} allowClear value={draft} onChange={e => setDraft(e.target.value)} />
      <Button type="primary" htmlType="submit">更新推荐</Button>
      <p className="rd-muted basis-full text-xs">兴趣保存在当前浏览器。库内推荐在本地计算，联网查找时可先编辑检索词。</p>
    </form>}
    {!active ? <p role="status">正在分析文献关联…</p> : active.error ?
      <p role="alert">读取失败。{active.error} <Button size="small" onClick={() => setReload(r => r + 1)}>重试</Button></p> :
      active.data && <>
        {active.data.available > active.data.papers.length &&
          <p className="rs-warning">共 {active.data.available} 篇可检索文献，本次分析优先选取收藏和近期访问的 {active.data.papers.length} 篇。</p>}
        {'edges' in active.data ? <KnowledgeGraph tools={props} result={active.data} refresh={() => setReload(v => v + 1)} /> :
          <Recommendations result={active.data} tools={props} interests={interests} />}
      </>}
  </>;
}
