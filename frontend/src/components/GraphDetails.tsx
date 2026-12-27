import { Button } from 'antd';
import { useEffect, useState } from 'react';
import { getDocumentProfile, type ReadingArtifact, type Source } from '../services/api';
import type { Props } from './ResearchDiscovery';
import { isClue, other, paperName, samePair, types, type Link, type Model, type Network, type Paper } from './graphModel';
import { buildTimeline } from './researchTimeline';

type DetailProps = {
  model: Model; data: Network; id: string; tools: Props; inspect: (id: string) => void;
  focus: (id: string) => void; ask: (question: string) => void; scope: Set<string>; visibleMentions: Set<string>;
  timeline?: boolean;
  showAllAuthors: boolean;
};

const origins: Record<string, string> = {
  explicit: '原文提问 · 中文转述', objective: '研究目标归纳 · 待核实', challenge: '难点归纳 · 待核实',
  local: '规则归纳 · 待核实', insight: 'AI 提炼 · 待核实', profile: '文献卡片 · 待核实',
};

const methodRoles = [['proposed', '本文提出'], ['uses', '本文采用'], ['compares', '对比基线'], ['mentions', '仅提及']] as const;

function ProblemText({ link, tools }: {link: Link; tools?: Props}) {
  const source = link.proof;
  return <div className="kg-note kg-question">
    <strong>研究问题</strong> · {origins[link.question_origin ?? ''] ?? '原文依据'}
    <p>{link.question}</p>
    {source?.page_check === 'review_layout' && <small>本页未连续匹配该段文字，请核对跨行或分栏。</small>}
    {tools && source && <button className="kg-text" onClick={() => tools.onPreview(source)}>
      核对原句{source.page_index != null && ' · 第 ' + (source.page_index + 1) + ' 页'} ↗
    </button>}
  </div>;
}

function SourceButton({ source, tools }: { source: Source; tools: Props }) {
  return <button type="button" className="kg-source" onClick={() => tools.onPreview(source)}>
    <span>{source.filename} · {source.page_index == null ? '核对原文' : '第 ' + (source.page_index + 1) + ' 页'} ↗</span>
    <q>{source.excerpt}</q>
    <small>{source.page_check === 'review_layout' ? '本页未连续匹配该段文字，请核对跨行或分栏'
      : source.page_check === 'unavailable' ? '尚未核对 PDF 文本层，请查看原页'
      : source.page_check === 'continuous' ? '本页文字匹配，关系仍需核实'
      : source.rects?.length ? '按片段定位，请核对原文' : '缺少精确坐标，请核对原文'}</small>
  </button>;
}

function PaperNotes({ paper, data, tools, problems }: { paper: Paper; data: Network; tools: Props; problems: Link[] }) {
  const [artifact, setArtifact] = useState<ReadingArtifact | null>(null);
  useEffect(() => {
    if (!paper.version_id) return;
    const controller = new AbortController();
    void getDocumentProfile(paper.id, paper.version_id, controller.signal).then(result => {
      if (!controller.signal.aborted && result.artifact?.version_id === paper.version_id) setArtifact(result.artifact);
    }).catch(() => { /* An unavailable profile does not prevent local exploration. */ });
    return () => controller.abort();
  }, [paper.id, paper.version_id]);
  const notes = data.insights?.[paper.id] ?? [];
  return <>
    {problems.map(link => <ProblemText key={link.id} link={link} tools={tools} />)}
    {!problems.length && <p className="kg-muted">未找到可核实的研究问题。可选择此论文进行 AI 提炼。</p>}
    {([
      ['method', '核心方法', 'methodology'],
      ['contribution', '创新点', null], ['result', '实验结果', 'findings'], ['limitation', '局限性', 'limitations'],
    ] as const).map(([id, label, facet]) => {
      const cached = notes.find(n => n.kind === id);
      const note = facet && artifact?.notes.find(n => n.id === artifact.fields[facet]?.[0]);
      if (!cached && !note) return null;
      const source = cached?.proof ?? note?.evidence[0];
      return <div className="kg-note" key={id}><strong>{label}</strong> · {cached ? 'AI 提炼' : '文献卡片'} · 待核实
        <p>{cached?.text ?? note?.text}</p>
        {source && <button className="kg-text" onClick={() => tools.onPreview(source)}>核对原句{source.page_index != null && ' · 第 ' + (source.page_index + 1) + ' 页'} ↗</button>}
      </div>;
    })}
    {!notes.length && !artifact && problems.length > 0 && <p className="kg-muted">可用「AI 提炼」补充方法、创新点与结果。</p>}
  </>;
}

function Relation({ edge, model, tools, inspect }: {edge: Link; model: Model; tools: Props; inspect: (id: string) => void}) {
  const evidence = edge.examples ?? (edge.proof ? [edge.proof] : []);
  const alternatives = model.papers.has(edge.target)
    ? model.pairs.filter(e => e.id !== edge.id && samePair(e, edge)) : [];
  const cautions: Record<string, string> = {
    pretrains: '用于预训练或预训练组件，不能据此判断本文的评测基准。',
    auxiliary: '用于辅助计算或阈值判定，不能直接作为论文主任务的成绩。',
    mentions: '原文出现此名称，尚不足以确认实际使用。',
    shared: '两篇正文都提及了这些名称。下方原句核对首个术语，不能据此判断引用或实际使用。',
    common: '两篇均有使用同一数据集的依据。比较数值前，请核对任务、数据划分和指标定义。',
    author: '作者姓名相同，尚未核实身份。', authored: '作者按姓名匹配，可能存在同名作者。',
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
    {edge.question ? <ProblemText link={edge} /> : edge.detail && <p>{edge.detail}</p>}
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

function AuthorProfile({ model, links, inspect }: {model: Model; links: Link[]; inspect: (id: string) => void}) {
  const byline = links.filter(e => e.kind === 'authored');
  const { groups } = buildTimeline(model, new Set(byline.map(e => e.source)), 'topic');
  return <>
    <p className="kg-muted">列出当前范围内的全部同名署名，含普通合著。研究方向来自这些论文的原文。</p>
    <h4>研究方向</h4>
    {groups.length ? <div className="kg-actions">
      {groups.map(g => <button key={g.id} className="rs-tag" onClick={() => inspect(g.id)}>
        {g.label} · {g.papers.length} 篇
      </button>)}
    </div> : <p className="kg-muted">暂无可核实的研究方向。</p>}
    <h4>参与论文 · {byline.length} 篇</h4>
    {byline.map(e => {
      const p = model.papers.get(e.source)!;
      return <div className="kg-overview" key={e.id}>
        <div className="kg-row">
          <button onClick={() => inspect(p.id)}>{paperName(p)}</button><span>{p.year ?? '年份未知'}</span>
        </div>
        <p className="kg-muted">{p.title}</p>
        <button className="kg-text" onClick={() => inspect(e.id)}>{e.label} · 查看依据 ›</button>
      </div>;
    })}
  </>;
}

export default function GraphDetails({ model, data, id, tools, inspect, focus, ask, scope, visibleMentions, timeline, showAllAuthors }: DetailProps) {
  const node = model.index.get(id);
  const edge = model.linkIndex.get(id);
  const paper = model.papers.get(id);
  const adjacent = (model.adjacent.get(id) ?? []).filter(e => scope.has(e.source)
    && (!paper || e.kind !== 'authored' || showAllAuthors || e.author_roles?.length)
    && (!model.papers.has(e.target) || scope.has(e.target)) && (e.kind !== 'mentions' || visibleMentions.has(e.id)));
  const clues = adjacent.filter(isClue);
  const methods = paper ? adjacent.filter(e => model.index.get(e.target)?.kind === 'method'
    && methodRoles.some(([kind]) => kind === e.kind)) : [];
  const relations = adjacent.filter(e => !isClue(e) && !methods.includes(e));
  const related = adjacent.filter(e => e.kind !== 'mentions');
  const papers = [...new Set(related.map(e => e.source))];
  const concepts = adjacent.filter(e => !model.papers.has(e.target) && e.kind !== 'authored' && e.kind !== 'mentions');
  const topics = concepts.filter(e => model.index.get(e.target)?.kind === 'topic');
  const problems = related.filter(e => e.kind === 'addresses' && e.question);
  if (edge) return <Relation edge={edge} model={model} tools={tools} inspect={inspect} />;
  if (!node) {
    const hubs = model.nodes.filter(n => ['topic','dataset'].includes(n.kind)).map(n => ({
      n, total: (model.adjacent.get(n.id) ?? []).filter(e => scope.has(e.source) && ['studies', 'uses'].includes(e.kind)).length,
    })).filter(item => item.total > 1).sort((a, b) => b.total - a.total);
    return <>
      <h3>研究概览</h3>
      <p className="kg-muted">{timeline ? '点击论文查看详情，点击归组依据核对原文。发表先后不代表技术继承。'
        : '点节点看关联，点连线查原文。双击节点可聚焦，拖动节点可调整位置。'}</p>
      {!!hubs.length && <h4>共同研究方向与数据集</h4>}
      {hubs.slice(0, 5).map(({ n, total }) => <button className="kg-row" key={n.id} onClick={() => inspect(n.id)}>
        <i style={{background:types[n.kind][1]}} /> <b>{n.label}</b><span>{total} 篇 ›</span>
      </button>)}
      <h4>论文与研究问题 · {scope.size} 篇</h4>
      {[...model.papers.values()].filter(p => scope.has(p.id)).map(p => {
        const problem = model.adjacent.get(p.id)?.find(e => e.kind === 'addresses' && e.question);
        return <div key={p.id} className="kg-overview">
          <div className="kg-row">
            <input type="checkbox" aria-label={'选择 ' + p.filename} checked={tools.selectedIds.includes(p.id)} onChange={() => tools.onSelect(p.id)} />
            <button onClick={() => inspect(p.id)} title={p.title}>{paperName(p)}</button><span>{p.year ?? '年份未知'}</span>
          </div>
          {problem ? <button className="kg-question-link" title="查看问题与原文依据" onClick={() => inspect(problem.id)}>
            <small>{origins[problem.question_origin ?? ''] ?? '待核实'}</small><br />{problem.question} <span>›</span>
          </button> : <span className="kg-muted">研究问题待核实</span>}
        </div>;
      })}
    </>;
  }
  return <>
    <div className="kg-kind"><i style={{background:types[node.kind][1]}} />{types[node.kind][0]}
      <button onClick={() => focus(id)} className="kg-text">聚焦关系</button></div>
    <h3>{node.label}</h3>
    {paper ? <>
      <p>{paper.title}</p>
      <p className="kg-muted">{[paper.year, ...adjacent.filter(e => e.kind === 'authored')
        .map(e => model.index.get(e.target)?.label)].filter(Boolean).join(' · ')}</p>
      {adjacent.filter(e => e.metadata_name).map(e =>
        <button className="kg-text" key={e.id} onClick={() => inspect(e.id)}>{e.detail} ↗</button>)}
      <div className="kg-actions">
        <Button type="primary" size="small" onClick={() => tools.onOpen(paper.id)}>阅读原文</Button>
        <Button size="small" onClick={() => tools.onSelect(id)}>{tools.selectedIds.includes(id) ? '取消选择' : '加入对比'}</Button>
      </div>
      {topics.length > 0 && <p>研究方向 · {topics.map(e => model.index.get(e.target)?.label).join('、')}</p>}
      {methods.length > 0 && <>
        <h4>技术方法 · {methods.length}</h4>
        {methodRoles.map(([kind, label]) => {
          const items = methods.filter(e => (e.method_role || e.kind) === kind);
          if (!items.length) return null;
          return <section key={kind} aria-label={label}>
            <p className="kg-muted mb-1">{label} · {items.length}</p>
            <div className="kg-actions">
              {items.map(e => <button key={e.id} type="button" className="rs-tag"
                title={'查看' + label + '的原文依据'} onClick={() => inspect(e.id)}>
                {model.index.get(e.target)?.label}{e.proof?.page_index != null && ' · 第 ' + (e.proof.page_index + 1) + ' 页'}
              </button>)}
            </div>
          </section>;
        })}
      </>}
      <PaperNotes key={JSON.stringify([id, paper.version_id])} paper={paper} data={data} tools={tools} problems={problems} />
    </> : <>
      {node.kind === 'author' ? <AuthorProfile model={model} links={related} inspect={inspect} /> :
      problems.length ? problems.map(link => <div key={link.id}>
        <button className="kg-text" onClick={() => inspect(link.source)}>{model.index.get(link.source)?.label} ›</button>
        <ProblemText link={link} tools={tools} />
      </div>) : <p className="kg-muted">{node.description}</p>}
      {node.kind === 'dataset' && <button className="kg-text" onClick={() => ask('哪些论文使用了 ' + node.label + ' 数据集？')}>查询使用依据 →</button>}
      {papers.length > 0 && papers.length <= 6 && <div className="kg-actions">
        {papers.length >= 2 && <Button size="small" type="primary" onClick={() => tools.onAnalyze('compare', papers, node.label)}>对比 {papers.length} 篇</Button>}
        <Button size="small" onClick={() => tools.onAnalyze('review', papers, node.label)}>生成综述</Button>
      </div>}
      {node.kind === 'dataset' && related.some(e => e.kind === 'uses' && (!e.dataset_role || e.dataset_role === 'evaluation') &&
        model.adjacent.get(e.source)?.some(m => m.kind === 'measures')) &&
        <details className="kg-note"><summary>查看相关论文的评价指标</summary>
          <p className="kg-muted">下列是论文级指标，具体实验设置与数值请核对结果表。</p>
          {related.filter(e => e.kind === 'uses' && (!e.dataset_role || e.dataset_role === 'evaluation'))
            .map(e => <div key={e.id}>{model.index.get(e.source)?.label} · {(model.adjacent.get(e.source) ?? [])
            .filter(m => m.kind === 'measures').map(m => <button className="kg-text mr-2" key={m.id} onClick={() => inspect(m.id)}>{model.index.get(m.target)?.label}</button>)}
            {e.proof && <SourceButton source={e.proof} tools={tools} />}</div>)}
        </details>}
    </>}
    <button className="kg-text" onClick={() => tools.onSearchOnline(paper?.title || node.label)}>联网扩展相关论文 ↗</button>
    {node.kind !== 'author' && (!methods.length || !!relations.length) && <h4>关联与依据 · {relations.length}</h4>}
    {node.kind !== 'author' && relations.map(e => <button key={e.id} className="kg-row" onClick={() => inspect(e.id)}>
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
