import { useEffect, useMemo, useRef, useState } from 'react';
import { Button, Input, Modal, Select, message } from 'antd';
import { API_BASE_URL, type Source } from '../services/api';
import GraphCanvas from './GraphCanvas';
import PaperRelations from './PaperRelations';
import GraphDetails from './GraphDetails';
import TimelineGroups from './TimelineGroups';
import { buildTimeline, type TimelineKind } from './researchTimeline';
import type { Props } from './ResearchDiscovery';
import { ResearchModelSettings } from './ResearchModelSettings';
import { useResearchModels } from './useResearchModels';
import { answerLines, matches, prepare, relationNames, sliceGraph, types,
  type Answer, type Kind, type Network, type View } from './graphModel';
import './knowledge-graph.css';

const defaults: Kind[] = ['paper','topic','problem'];
const views: [View, string][] = [['network','知识网络'],['papers','论文关系'],['timeline','研究时间线']];
const allTypes = Object.keys(types) as Kind[];
const presets = ['每篇论文分别研究什么问题？','有哪些共同的研究方向？','这些论文用了哪些方法？','这些论文用了哪些评价指标？','这些研究有哪些局限？'];
const noHighlights: string[] = [];

async function graphRequest<T>(action: 'ask' | 'refine', params: object, signal: AbortSignal): Promise<T> {
  const response = await fetch(API_BASE_URL + '/research/graph/' + action, {
    method: 'POST', signal, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(params),
  });
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) throw new Error(response.status === 404 ? '请重启新版后端，加载图谱接口。' :
    typeof data?.detail === 'string' ? data.detail : '无法读取图谱，请检查后端服务。');
  return data;
}

function AnswerText({ answer, preview }: {answer: Answer; preview: (s: Source) => void}) {
  const references = answer.sources.map(s => <button className="kg-text" key={s.citation_number} onClick={() => preview(s)}>
    [{s.citation_number}] {s.filename}{s.page_index != null && ' · 第 ' + (s.page_index + 1) + ' 页'} ↗
  </button>);
  return <div className="kg-answer">
    <h4>{answer.mode === 'ai' ? 'AI 分析' : '本地查询'} · {answer.sources.length} 处依据</h4>
    {answer.warning && <p className="rs-warning">{answer.warning}</p>}
    {answerLines(answer).map((line, row) => <p key={row}>{line.split(/(\[\d+\])/).map((part, i) => {
      const ref = /^\[(\d+)\]$/.exec(part);
      const source = ref && answer.sources.find(s => s.citation_number === Number(ref[1]));
      return source ? <button key={i} className="rs-citation" title={source.filename + '\n' + source.excerpt}
        onClick={() => preview(source)}>{ref[1]}</button> : part;
    })}</p>)}
    {references.length > 4 ? <details className="kg-note"><summary>查看全部 {references.length} 处原文</summary>
      <div className="mt-2 grid gap-2">{references}</div>
    </details> : references}
  </div>;
}

export default function KnowledgeGraph({ result, tools, refresh }: {result: Network; tools: Props; refresh: () => void}) {
  const model = useMemo(() => prepare(result), [result]);
  const [view, setView] = useState<View>('network');
  const explore = view === 'papers';
  const [timelineKind, setTimelineKind] = useState<TimelineKind>('topic');
  const [groupId, setGroupId] = useState('');
  const [selected, setSelected] = useState('');
  const [focus, setFocus] = useState('');
  const [kinds, setKinds] = useState<Kind[]>(defaults);
  const [year, setYear] = useState('');
  const [relation, setRelation] = useState('');
  const [mentions, setMentions] = useState(false);
  const [showAllAuthors, setShowAllAuthors] = useState(false);
  const [selectedOnly, setSelectedOnly] = useState(false);
  const [full, setFull] = useState(false);
  const [filters, setFilters] = useState(true);
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState<Answer>();
  const [panel, setPanel] = useState<'details' | 'ask'>('details');
  const [history, setHistory] = useState<string[]>([]);
  const [pending, setPending] = useState<'ask' | 'refine'>();
  const [error, setError] = useState('');
  const request = useRef<AbortController | null>(null);
  const models = useResearchModels(false);
  const selectedIds = selectedOnly && tools.selectedIds.length ? tools.selectedIds : null;
  const highlights = useMemo(() => panel === 'ask' && answer ? [...answer.node_ids, ...answer.link_ids] : noHighlights, [panel, answer]);
  const graph = useMemo(() => sliceGraph(model, { view, year, selectedIds, relation, kinds,
    focus, highlight: highlights, showMentions: mentions, showAllAuthors }),
    [model, view, year, selectedIds, relation, kinds, focus, highlights, mentions, showAllAuthors]);
  const visibleMentions = new Set(graph.links.filter(e => e.kind === 'mentions').map(e => e.id));
  const timeline = useMemo(() => view === 'timeline' ? buildTimeline(model, graph.allowed, timelineKind) : null,
    [model, graph.allowed, timelineKind, view]);
  const filteringGroup = !!timeline && !!groupId;
  const group = timeline?.groups.find(g => g.id === groupId);
  // A year or selection filter may exclude an entire group. Never widen that query to the whole library.
  const scope = filteringGroup ? new Set(group?.papers.map(p => p.id)) : graph.allowed;
  const selectedNode = model.index.get(selected);
  const activeEdge = model.linkIndex.get(selected);
  const isPair = activeEdge && model.papers.has(activeEdge.target);
  const scoped = isPair ? [activeEdge.source, activeEdge.target] :
    selectedNode?.kind === 'paper' ? [selected] : [...scope];
  const targets = filteringGroup ? scoped : tools.selectedIds.length ? tools.selectedIds : scoped;
  const years = Array.from(new Set(result.papers.map(p => String(p.year ?? 'unknown')))).sort();
  const supported = !!result.entities && !!result.links;

  useEffect(() => () => request.current?.abort(), []);
  useEffect(() => {
    if (!full) return;
    const close = (e: KeyboardEvent) => { if (e.key === 'Escape' && !document.querySelector('[role="dialog"]')) setFull(false); };
    document.addEventListener('keydown', close);
    return () => document.removeEventListener('keydown', close);
  }, [full]);

  function clearAnswer() {
    if (pending === 'ask') {
      request.current?.abort();
      request.current = null;
      setPending(undefined);
    }
    setError(''); setAnswer(undefined);
  }
  function inspect(id: string) {
    if (id !== selected) clearAnswer();
    if (id !== selected) setHistory(previous => id ? [...previous.slice(-12), selected] : []);
    setSelected(id); setPanel('details');
  }
  function resetScope() {
    clearAnswer();
    setSelected(''); setFocus(''); setHistory([]); setPanel('details'); setRelation('');
  }
  function reset() {
    resetScope(); setYear(''); setSelectedOnly(false); setKinds(defaults); setMentions(false); setGroupId('');
    setShowAllAuthors(false);
  }
  function chooseGroup(id: string) {
    resetScope(); setGroupId(id);
  }
  function locate(id: string) {
    const node = model.index.get(id);
    if (!node || !model.coreIds.has(id)) return;
    if (node.kind !== 'paper' || view === 'timeline') setView('network');
    if (node.kind !== 'paper' && !kinds.includes(node.kind)) setKinds([...kinds, node.kind]);
    setYear(''); setSelectedOnly(false); setRelation(''); setFocus(id); inspect(id);
  }
  function leave() { setFull(false); }
  const actions: Props = { ...tools,
    onSelect: id => { if (selectedIds) resetScope(); tools.onSelect(id); },
    onPreview: s => { leave(); tools.onPreview(s); },
    onSearchOnline: query => { leave(); tools.onSearchOnline(query); },
    onOpen: id => { leave(); tools.onOpen(id); },
  };
  async function run(action: 'ask' | 'refine', ai: boolean, text = question) {
    if (request.current || (action === 'ask' && !scope.size)) return;
    const controller = new AbortController();
    request.current = controller;
    const timeout = window.setTimeout(() => controller.abort(), 115000);
    setError(''); setPending(action);
    if (action === 'ask') { setPanel('ask'); setAnswer(undefined); setQuestion(text); }
    try {
      if (action === 'refine') {
        const outcome = await graphRequest<{notes: number; edges: number}>('refine', {
          document_ids: targets, version_ids: Object.fromEntries(targets.map(id => [id, model.papers.get(id)?.version_id])),
        }, controller.signal);
        if (controller.signal.aborted) return;
        message.success('已保存 ' + outcome.notes + ' 条论文要点、' + outcome.edges + ' 条论文关系。点击论文查看。');
        refresh();
      } else {
        const outcome = await graphRequest<Answer>('ask', { question: text.trim(), ai, document_ids: isPair ? scoped : [...scope],
          focus_id: isPair ? null : selectedNode?.id ?? (focus || null) }, controller.signal);
        if (controller.signal.aborted) return;
        setAnswer(outcome);
        if (outcome.node_ids.length && !timeline) setView('network');
      }
    } catch (e) {
      if (request.current === controller) setError(controller.signal.aborted ? '等待超时，请检查模型连接。' :
        e instanceof TypeError ? '无法连接图谱服务，请检查本机后端。' : e instanceof Error ? e.message : '请求失败。');
    } finally {
      clearTimeout(timeout);
      if (request.current === controller) { setPending(undefined); request.current = null; }
    }
  }
  function refine() {
    if (!targets.length || targets.length > 6 || targets.some(id => !model.papers.has(id))) {
      message.info('请在图谱中勾选 1–6 篇论文。'); return;
    }
    Modal.confirm({ title: '提炼 ' + targets.length + ' 篇文献的要点和关系？',
      content: '将下列论文的标题和部分正文发送给 DeepSeek，调用一次模型并在本机保存带出处的结果。可能产生费用。' +
        targets.map(id => model.papers.get(id)?.filename).join('、'),
      okText: '开始提炼', cancelText: '取消', onOk: () => { void run('refine', true); } });
  }

  if (!result.papers.length) return <div className="rs-empty">暂无可检索的文献，请先在知识库完成入库。</div>;
  return <section className={'kg-shell' + (full ? ' kg-full' : '')} aria-label="科研知识图谱">
    {!supported && <p className="rs-warning">当前后端仅支持论文间关系，请重启新版后端后刷新图谱。</p>}
    <div className="kg-top">
      <div className="kg-segment">{views.map(([id, title]) =>
        <button key={id} aria-pressed={view === id} onClick={() => { resetScope(); setView(id); }}>{title}</button>)}</div>
      {explore ? null : timeline ? <Select className="kg-search" aria-label="选择时间线分组" value={groupId}
        showSearch={{ optionFilterProp: 'label' }}
        options={[
          { value: '', label: timelineKind === 'topic' ? '全部研究方向' : '全部数据集与基准' },
          ...(filteringGroup && !group ? [{ value: groupId, label: (model.index.get(groupId)?.label ?? '所选分组') + ' · 0 篇' }] : []),
          ...timeline.groups.map(g => ({ value: g.id, label: g.label + ' · ' + g.papers.length + ' 篇' })),
        ]} onChange={chooseGroup} /> :
      <Select className="kg-search" aria-label="搜索节点" showSearch value={null} placeholder="搜索论文、研究问题、数据集、方法…"
        filterOption={(value, option) => !!option && matches(model, model.index.get(option.value)!, value)}
        options={model.nodes.filter(n => n.kind === 'author' ? graph.authorIds.has(n.id) : model.coreIds.has(n.id)).map(n => ({
          value: n.id, label: types[n.kind][0] + ' · ' + n.label, title: n.description,
        }))}
        onChange={locate} />}
      <div className="kg-actions">
        {!explore && <Button size="small" onClick={() => setFilters(!filters)}>{filters ? '收起筛选' : '展开筛选'}</Button>}
        <Button size="small" disabled={!!pending} onClick={refresh}>刷新图谱</Button>
        <Button size="small" onClick={() => setFull(!full)}>{full ? '退出全屏' : '全屏'}</Button>
      </div>
    </div>
    {!!error && <p role="alert" className="rs-warning">{error}</p>}
    {explore && <PaperRelations model={model} tools={actions} />}
    {!explore && <><div className={'kg-body' + (filters ? '' : ' kg-nofilters')}>
      {filters && <aside className="kg-filters">
        {view === 'network' && <>
          <h4 title="数字表示当前年份、文献范围内有明确关系的节点数">节点类型</h4>
          {allTypes.map(kind => <label key={kind}>
            <input type="checkbox" checked={kinds.includes(kind)} disabled={kind === 'paper'}
              onChange={e => { resetScope(); setKinds(e.target.checked ? [...kinds, kind] : kinds.filter(k => k !== kind)); }} />
            <i style={{background:types[kind][1]}} />{types[kind][0]}
            <span>{graph.counts[kind]}</span>
          </label>)}
          {kinds.includes('author') && <div className="kg-author-filter">
            <label><input type="checkbox" checked={showAllAuthors}
              onChange={e => { resetScope(); setShowAllAuthors(e.target.checked); }} />显示全部作者</label>
            <p className="kg-muted">{showAllAuthors ? '包含全部署名作者。' : '仅列第一作者（含共同一作）及已确认的通讯作者。'}</p>
          </div>}
          <label className="kg-mentions">
            <input type="checkbox" checked={mentions} disabled={!mentions && !graph.mentionCount}
              onChange={e => {
                setMentions(e.target.checked);
                if (!e.target.checked) {
                  if (activeEdge?.kind === 'mentions') setSelected('');
                  setHistory(items => items.filter(id => model.linkIndex.get(id)?.kind !== 'mentions'));
                }
              }} />
            包含仅提及<span>{graph.mentionCount}</span>
          </label>
          <p className="kg-muted">{graph.valid ? '选择全部关系后可叠加提及。' : '仅在已有节点间加虚线，表示文中提到该概念。'}</p>
        </>}
        {view !== 'timeline' && <label className="kg-filter-title">关系类型
          <select value={graph.valid} onChange={e => { resetScope(); setRelation(e.target.value); }}>
            <option value="">全部关系</option>
            {graph.filters.map(kind => <option key={kind} value={kind}>{relationNames[kind] || kind}</option>)}
          </select></label>}
        <label className="kg-filter-title">发表年份
          <select value={year} onChange={e => { resetScope(); setYear(e.target.value); }}>
            <option value="">全部年份</option>
            {years.map(y => <option key={y} value={y}>{y === 'unknown' ? '年份未知' : y}</option>)}
          </select></label>
        <label><input type="checkbox" disabled={!tools.selectedIds.length} checked={!!selectedIds}
          onChange={e => { resetScope(); setSelectedOnly(e.target.checked); }} />仅查看已选</label>
        <button className="kg-text" onClick={reset}>重置筛选</button>
      </aside>}
      <div className="kg-middle">
        {timeline ? <div className="kg-head kg-tl-head">
          <div className="kg-segment" role="group" aria-label="时间线分组方式">
            <button aria-pressed={timelineKind === 'topic'} onClick={() => { chooseGroup(''); setTimelineKind('topic'); }}>按研究方向</button>
            <button aria-pressed={timelineKind === 'dataset'} onClick={() => { chooseGroup(''); setTimelineKind('dataset'); }}>按 Benchmark</button>
          </div>
          <span>{filteringGroup ? Number(!!group) : timeline.groups.length} 组 · {scope.size} 篇论文</span>
        </div> : <div className="kg-head">
          {highlights.length ? <button className="kg-text" onClick={() => setAnswer(undefined)}>问答定位 · 返回全图 ×</button>
            : focus ? <button className="kg-text" onClick={resetScope}>← 退出聚焦 · {model.index.get(focus)?.label}</button>
            : <strong>{graph.nodes.length + ' 个节点 · ' + graph.links.length + ' 条关系'}</strong>}
          <span>{graph.nodes.filter(n => n.kind === 'paper').length} / {result.papers.length} 篇论文</span>
        </div>}
        {timeline ? (scope.size ? <TimelineGroups key={timelineKind + groupId + year} kind={timelineKind}
          groups={group ? [group] : timeline.groups} ungrouped={group ? [] : timeline.ungrouped}
          single={filteringGroup} choose={chooseGroup} selected={selected} inspect={inspect} locate={locate} tools={actions} />
          : <div className="kg-empty">当前筛选范围内没有论文。<button className="kg-text" onClick={reset}>重置筛选</button></div>)
          : graph.nodes.length ? <div className="kg-canvas">
          <GraphCanvas key={view + focus + (highlights.length ? 'answer' : '')} nodes={graph.nodes} links={graph.links}
            selectedId={selected} highlightIds={highlights} onSelect={inspect} onFocus={locate} />
        </div> : <div className="kg-empty">该范围暂无匹配关系。<button className="kg-text" onClick={reset}>显示全部</button></div>}
        {view === 'network' && graph.nodes.some(n => n.kind === 'method') &&
          <p className="kg-muted">每篇论文的技术方法列在右侧。点方法看关联论文，点连线核对原文，点「对比基线」展开。</p>}
        {graph.limited && view !== 'timeline' && <p className="kg-muted">图中最多显示 65 个节点和 110 条关系，请搜索节点聚焦，或按年份缩小范围。</p>}
      </div>
      <aside className="kg-inspector">
        <div className="kg-segment">
          <button aria-pressed={panel === 'details'} onClick={() => setPanel('details')}>关系详情</button>
          <button aria-pressed={panel === 'ask'} onClick={() => setPanel('ask')}>图谱问答</button>
        </div>
        {!scope.size ? <p className="kg-muted">请调整分组或筛选条件。</p> : panel === 'details' ? <div className="kg-detail" key={selected}>
          {selected && <div className="kg-actions">
            {history.length > 0 && <button className="kg-text" onClick={() => { clearAnswer(); setSelected(history.at(-1) || ''); setHistory(history.slice(0,-1)); }}>← 返回</button>}
            <button className="kg-text" onClick={() => inspect('')}>研究概览</button>
          </div>}
          <GraphDetails tools={actions} model={model} data={result} id={selected} scope={scope} timeline={!!timeline}
            showAllAuthors={showAllAuthors} visibleMentions={visibleMentions}
            inspect={inspect} focus={locate} ask={q => void run('ask', false, q)} />
        </div> : <div className="kg-detail">
          <div className="kg-kind">{selectedNode ? '聚焦 · ' + selectedNode.label :
            isPair ? '查询范围 · 当前两篇论文' :
            focus ? '聚焦 · ' + model.index.get(focus)?.label : '查询范围 · ' + scope.size + ' 篇'}
            {(selected || focus) && <button className="kg-text" onClick={() => { setSelected(''); setFocus(''); clearAnswer(); }}>清除聚焦</button>}
          </div>
          <Input.TextArea aria-label="图谱问题" placeholder="例如，哪些论文使用了相同的数据集？" autoSize={{minRows: 3,maxRows: 7}}
            disabled={!!pending} maxLength={800} value={question} onChange={e => setQuestion(e.target.value)} />
          <div className="kg-actions">
            <Button size="small" disabled={!question.trim() || !!pending} onClick={() => void run('ask', false)}>本地查询</Button>
            <Button size="small" type="primary" disabled={!question.trim() || !!pending} onClick={() => void run('ask', true)}>AI 分析</Button>
            <ResearchModelSettings controller={models} disabled={!!pending} compact />
          </div>
          <p className="kg-muted">本地查询不联网。AI 分析会将问题及匹配的原文发给 DeepSeek。</p>
          {pending === 'ask' && <p role="status">正在查找图谱依据…</p>}
          {answer && <AnswerText answer={answer} preview={actions.onPreview} />}
          <h4>试试这些本地查询</h4>
          {isPair && <button className="kg-text" disabled={!!pending} onClick={() => void run('ask', false, '这两篇论文有什么关系？')}>这两篇论文有什么关系？</button>}
          {presets.map(p => <button key={p} className="kg-text" disabled={!!pending} onClick={() => void run('ask',false,p)}>{p}</button>)}
        </div>}
      </aside>
    </div>
    <div className="kg-bottom">
      <div className="kg-actions"><strong>已选 {tools.selectedIds.length} / 6</strong>
        {tools.selectedIds.map(id => <button key={id} className="rs-tag" onClick={() => actions.onSelect(id)}>
          {model.index.get(id)?.label ?? '范围外论文'} ×</button>)}
        {!tools.selectedIds.length && <span className="kg-muted">在研究概览中勾选论文，或点击论文加入对比</span>}
      </div>
      <div className="kg-actions">
        <Button disabled={!!pending || !targets.length} loading={pending === 'refine'} onClick={refine}>AI 提炼{targets.length <= 6 && targets.length ? ' ' + targets.length + ' 篇' : ''}</Button>
        <Button disabled={!tools.selectedIds.length} onClick={() => tools.onAnalyze('gaps', tools.selectedIds)}>创新点分析</Button>
        <Button disabled={!tools.selectedIds.length} onClick={() => tools.onAnalyze('review', tools.selectedIds)}>文献综述</Button>
        <Button type="primary" disabled={tools.selectedIds.length < 2} onClick={() => tools.onAnalyze('compare', tools.selectedIds)}>论文对比</Button>
      </div>
    </div></>}
  </section>;
}
