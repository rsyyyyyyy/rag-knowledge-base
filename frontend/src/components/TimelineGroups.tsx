import type { Paper } from './graphModel';
import { paperName } from './graphModel';
import type { Props } from './ResearchDiscovery';
import type { TimelineGroup, TimelineKind } from './researchTimeline';

interface TimelineProps {
  kind: TimelineKind;
  groups: TimelineGroup[];
  ungrouped: Paper[];
  single: boolean;
  selected: string;
  choose: (id: string) => void;
  inspect: (id: string) => void;
  locate: (id: string) => void;
  tools: Props;
}

export default function TimelineGroups({ kind, groups, ungrouped, single, selected, choose, inspect, locate, tools }: TimelineProps) {
  const byTopic = kind === 'topic';
  function paperRow(paper: Paper, group?: TimelineGroup) {
    const proof = group?.proofs.get(paper.id);
    const name = paperName(paper);
    return <article key={paper.id} className="kg-tl-paper" aria-current={selected === paper.id}>
      <div className="kg-actions">
        <button className="kg-text" onClick={() => inspect(paper.id)} title={paper.title}>{name}</button>
        {!!paper.authors.length && <span className="kg-muted" title={paper.authors.join('、')}>
          {paper.authors[0]}{paper.authors.length > 1 ? ' 等' : ''}
        </span>}
        {proof && <button className="kg-text" title={proof.excerpt} onClick={() => tools.onPreview(proof)}>
          归组依据{proof.page_index != null && ' · 第 ' + (proof.page_index + 1) + ' 页'}
        </button>}
        <button className="kg-text" onClick={() => locate(paper.id)}>查看关系 ↗</button>
      </div>
      {paper.title !== name && <button className="kg-tl-title" onClick={() => inspect(paper.id)}>{paper.title}</button>}
    </article>;
  }
  return <div className={'kg-timeline kg-tl-' + kind}>
    <p className="kg-muted">
      {byTopic ? '按原文支持的研究方向分组。' : '按原文评测基准分组，排除仅预训练、训练或验证的记录。版本分开显示，同组仍需核对任务和划分。'}
      同篇可跨组，同年论文并列。
    </p>
    {groups.map(group => <section key={group.id} className="kg-tl-group" aria-label={group.label}>
      <header className="kg-actions">
        <h3>{group.label}</h3>
        <span className="kg-muted">{group.papers.length} 篇</span>
        <button className="kg-text" onClick={() => choose(single ? '' : group.id)}>{single ? '全部分组' : '只看本组'}</button>
        {group.comparisonReady && group.papers.length >= 2 && group.papers.length <= 6 &&
          <button className="kg-text" title="在论文对比页打开本组论文"
            onClick={() => tools.onAnalyze('compare', group.papers.map(p => p.id), group.label)}>对比本组 ↗</button>}
      </header>
      {group.years.map(bucket => <div className="kg-tl-year" key={bucket.year ?? 'undated'}>
        <strong>{bucket.year ?? '年份待定'}</strong>
        <div>{bucket.papers.map(p => paperRow(p, group))}</div>
      </div>)}
    </section>)}
    {ungrouped.length > 0 && <details className="kg-tl-other" open={groups.length === 0}>
      <summary>未归组 · {ungrouped.length} 篇 · {byTopic ? '暂无研究方向依据' : '暂无明确的评测基准依据'}</summary>
      {ungrouped.map(p => paperRow(p))}
    </details>}
  </div>;
}
