import { Button } from 'antd';
import { useEffect, useState } from 'react';
import { getDocumentProfile, type ReadingArtifact, type Source } from '../services/api';
import type { Props } from './ResearchDiscovery';
import { isClue, other, paperName, samePair, types, type Link, type Model, type Network, type Paper } from './graphModel';

type DetailProps = {
  model: Model; data: Network; id: string; tools: Props; inspect: (id: string) => void;
  focus: (id: string) => void; ask: (question: string) => void; scope: Set<string>;
};

function SourceButton({ source, tools }: { source: Source; tools: Props }) {
  return <button type="button" className="kg-source" onClick={() => tools.onPreview(source)}>
    <span>{source.filename} · {source.page_index == null ? '核对原文' : '第 ' + (source.page_index + 1) + ' 页'} ↗</span>
    <q>{source.excerpt}</q>
  </button>;
}

function PaperNotes({ paper, data, tools }: { paper: Paper; data: Network; tools: Props }) {
  const [artifact, setArtifact] = useState<ReadingArtifact | null>(null);
  useEffect(() => {
    if (!paper.version_id) return;
    const controller = new AbortController();
    void getDocumentProfile(paper.id, paper.version_id, controller.signal).then(result => {
      if (!controller.signal.aborted) setArtifact(result.artifact);
    }).catch(() => { /* An unavailable profile does not prevent local exploration. */ });
    return () => controller.abort();
  }, [paper.id, paper.version_id]);
  const notes = data.insights?.[paper.id] ?? [];
  return <>
    {([
      ['problem', '研究问题', 'research_question'], ['method', '核心方法', 'methodology'],
      ['contribution', '创新点', null], ['result', '实验结果', 'findings'], ['limitation', '局限性', 'limitations'],
    ] as const).map(([id, label, facet]) => {
      const cached = notes.find(n => n.kind === id);
      const note = facet && artifact?.notes.find(n => n.id === artifact.fields[facet]?.[0]);
      if (!cached && !note) return null;
      const source = cached?.proof ?? note?.evidence[0];
      return <div className="kg-note" key={id}><strong>{label}</strong> · {cached ? 'AI 提炼' : '文献卡片'}
        <p>{cached?.text ?? note?.text}</p>
        {source && <button className="kg-text" onClick={() => tools.onPreview(source)}>核对原句{source.page_index != null && ' · 第 ' + (source.page_index + 1) + ' 页'} ↗</button>}
      </div>;
    })}
    {!notes.length && !artifact && <p className="kg-muted">勾选论文后可用「AI 提炼」补充有原文依据的研究问题、方法、创新点与结果。</p>}
  </>;
}

function Relation({ edge, model, tools, inspect }: {edge: Link; model: Model; tools: Props; inspect: (id: string) => void}) {
  const evidence = edge.examples ?? (edge.proof ? [edge.proof] : []);
  const alternatives = model.papers.has(edge.target)
    ? model.pairs.filter(e => e.id !== edge.id && samePair(e, edge)) : [];
  const cautions: Record<string, string> = {
    mentions: '原文出现此名称，尚不足以确认实际使用。',
    shared: '两篇正文都提及了这些名称。下方原句核对首个术语，不能据此判断引用或实际使用。',
    common: '两篇均有使用同一数据集的依据。比较数值前，请核对任务、数据划分和指标定义。',
    author: '作者姓名相同，尚未核实身份。', authored: '依据文献作者字段，可能有同名作者。',
    topic: '标题、标签和摘要或开篇正文存在关键词重合。', citation: '参考文献区匹配到库内唯一 DOI 或完整题名。箭头指向被引论文。',
    semantic: '按论文正文向量的相似程度估算，仅供探索，不能据此判断引用、方法继承或实验结论。',
  };
  return <>
    <div className="kg-pair">
      {[edge.source, edge.target].map((id, i) => <div key={id}>
        {i === 1 && <small>{edge.directed ? '↓ ' : '↕ '}{edge.label}</small>}
        <button onClick={() => inspect(id)}>{model.index.get(id)?.label}</button>
      </div>)}
    </div>
    {alternatives.some(e => !isClue(e)) && <div className="kg-actions">其他关系
      {alternatives.filter(e => !isClue(e)).map(e =>
        <button key={e.id} className="rs-tag" onClick={() => inspect(e.id)}>{e.label}{e.directed && (e.source === edge.source ? ' ↓' : ' ↑')}</button>)}
    </div>}
    {edge.detail && <p>{edge.detail}</p>}
    {cautions[edge.kind] && <p className="kg-muted">{cautions[edge.kind]}</p>}
    {edge.examples && ['improves','compares','contrast'].includes(edge.kind) &&
      <p className="kg-muted">AI 判断，已定位原句。请对照两篇原文核实关系。</p>}
    {!!evidence.length && <h4>原文依据 · {evidence.length}</h4>}
    {evidence.map((s, i) => <SourceButton key={i} source={s} tools={tools} />)}
    {model.papers.has(edge.target) && <Button size="small" onClick={() => tools.onAnalyze('compare', [edge.source, edge.target], '')}>对比这两篇</Button>}
    {alternatives.some(isClue) && <details className="kg-note"><summary>查看相似度线索</summary>
      {alternatives.filter(isClue).map(e =>
        <button key={e.id} className="kg-row" onClick={() => inspect(e.id)}>{e.label} ›</button>)}
    </details>}
  </>;
}

export default function GraphDetails({ model, data, id, tools, inspect, focus, ask, scope }: DetailProps) {
  const node = model.index.get(id);
  const edge = model.linkIndex.get(id);
  const paper = model.papers.get(id);
  const adjacent = (model.adjacent.get(id) ?? []).filter(e => scope.has(e.source) && (!model.papers.has(e.target) || scope.has(e.target)));
  const clues = adjacent.filter(isClue);
  const relations = adjacent.filter(e => !isClue(e));
  const related = adjacent.filter(e => e.kind !== 'mentions');
  const papers = [...new Set(related.map(e => e.source))];
  const concepts = adjacent.filter(e => !model.papers.has(e.target) && e.kind !== 'authored' && e.kind !== 'mentions');
  const topics = concepts.filter(e => model.index.get(e.target)?.kind === 'topic');
  if (edge) return <Relation edge={edge} model={model} tools={tools} inspect={inspect} />;
  if (!node) {
    const hubs = model.nodes.filter(n => ['topic','dataset'].includes(n.kind)).map(n => ({
      n, total: (model.adjacent.get(n.id) ?? []).filter(e => scope.has(e.source) && e.kind !== 'mentions').length,
    })).filter(item => item.total > 1).sort((a, b) => b.total - a.total);
    return <>
      <h3>研究概览</h3>
      <p className="kg-muted">点节点看关联，点连线查原文。双击节点可聚焦，拖动节点可调整位置。</p>
      {!!hubs.length && <h4>共同研究方向与数据集</h4>}
      {hubs.slice(0, 5).map(({ n, total }) => <button className="kg-row" key={n.id} onClick={() => inspect(n.id)}>
        <i style={{background:types[n.kind][1]}} /> <b>{n.label}</b><span>{total} 篇 ›</span>
      </button>)}
      <h4>范围内文献 · {scope.size}</h4>
      {[...model.papers.values()].filter(p => scope.has(p.id)).map(p => <div key={p.id} className="kg-row">
        <input type="checkbox" aria-label={'选择 ' + p.filename} checked={tools.selectedIds.includes(p.id)} onChange={() => tools.onSelect(p.id)} />
        <button onClick={() => inspect(p.id)} title={p.title}>{paperName(p)}</button><span>{p.year ?? '年份未知'}</span>
      </div>)}
    </>;
  }
  return <>
    <div className="kg-kind"><i style={{background:types[node.kind][1]}} />{types[node.kind][0]}
      <button onClick={() => focus(id)} className="kg-text">聚焦关系</button></div>
    <h3>{node.label}</h3>
    {paper ? <>
      <p>{paper.title}</p>
      <p className="kg-muted">{[paper.year, paper.authors.join('、')].filter(Boolean).join(' · ')}</p>
      <div className="kg-actions">
        <Button type="primary" size="small" onClick={() => tools.onOpen(paper.id)}>阅读原文</Button>
        <Button size="small" onClick={() => tools.onSelect(id)}>{tools.selectedIds.includes(id) ? '取消选择' : '加入对比'}</Button>
      </div>
      {topics.length > 0 && <p>研究方向 · {topics.map(e => model.index.get(e.target)?.label).join('、')}</p>}
      <PaperNotes key={id} paper={paper} data={data} tools={tools} />
    </> : <>
      <p className="kg-muted">{node.description}</p>
      {node.kind === 'dataset' && <button className="kg-text" onClick={() => ask('哪些论文使用了 ' + node.label + ' 数据集？')}>查询使用依据 →</button>}
      {papers.length > 0 && papers.length <= 6 && <div className="kg-actions">
        {papers.length >= 2 && <Button size="small" type="primary" onClick={() => tools.onAnalyze('compare', papers, node.label)}>对比 {papers.length} 篇</Button>}
        <Button size="small" onClick={() => tools.onAnalyze('review', papers, node.label)}>生成综述</Button>
      </div>}
      {node.kind === 'dataset' && related.some(e => model.adjacent.get(e.source)?.some(m => m.kind === 'measures')) &&
        <details className="kg-note"><summary>查看相关论文的评价指标</summary>
          <p className="kg-muted">下列是论文级指标，具体实验设置与数值请核对结果表。</p>
          {related.map(e => <div key={e.id}>{model.index.get(e.source)?.label} · {(model.adjacent.get(e.source) ?? [])
            .filter(m => m.kind === 'measures').map(m => <button className="kg-text mr-2" key={m.id} onClick={() => inspect(m.id)}>{model.index.get(m.target)?.label}</button>)}
            {e.proof && <SourceButton source={e.proof} tools={tools} />}</div>)}
        </details>}
    </>}
    <button className="kg-text" onClick={() => tools.onSearchOnline(paper?.title || node.label)}>联网扩展相关论文 ↗</button>
    <h4>关联与依据 · {relations.length}</h4>
    {relations.map(e => <button key={e.id} className="kg-row" onClick={() => inspect(e.id)}>
      <b>{model.index.get(other(e, id))?.label}</b>
      <span>{e.kind === 'citation' && e.target === id ? '被引用' : e.label}{e.proof?.page_index != null && ' · p.' + (e.proof.page_index + 1)} ›</span>
    </button>)}
    {clues.length > 0 && <details className="kg-note"><summary>相似度线索 · {clues.length}</summary>
      {clues.map(e => <button key={e.id} className="kg-row" onClick={() => inspect(e.id)}>
        <b>{model.index.get(other(e, id))?.label}</b><span>{e.label} ›</span>
      </button>)}
    </details>}
  </>;
}
