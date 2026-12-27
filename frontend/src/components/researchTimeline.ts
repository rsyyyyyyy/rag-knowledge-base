import type { Source } from '../services/api';
import type { Model, Paper } from './graphModel';

export type TimelineKind = 'topic' | 'dataset';

export interface TimelineGroup {
  id: string;
  label: string;
  comparisonReady?: boolean;
  proofs: Map<string, Source>;
  papers: Paper[];
  years: { year: number | null; papers: Paper[] }[];
}

function byTitle(a: Paper, b: Paper) {
  return a.title.localeCompare(b.title, 'zh-CN') || a.id.localeCompare(b.id);
}

export function buildTimeline(model: Model, allowed: ReadonlySet<string>, kind: TimelineKind) {
  const role = kind === 'topic' ? 'studies' : 'uses';
  const byEntity = new Map<string, TimelineGroup>();
  const remaining = new Set(allowed);
  const directions = new Map<string, Set<string>>();
  if (kind === 'dataset') {
    for (const { source, target, kind: relation, proof } of model.links) {
      const paper = model.papers.get(source);
      if (relation !== 'studies' || !paper || model.index.get(target)?.kind !== 'topic' ||
          proof?.id !== source || !proof.excerpt?.trim() ||
          (paper.version_id && [proof.version_id, proof.document_version_id].some(v => v && v !== paper.version_id))) continue;
      if (!directions.has(source)) directions.set(source, new Set());
      directions.get(source)!.add(target);
    }
  }

  // Use the full evidence graph, independent of the canvas limits and the mentions toggle.
  for (const { source, target, kind: relation, proof, dataset_role } of model.links) {
    if (relation !== role || !allowed.has(source)) continue;
    // Legacy graph responses omit roles. Explicit training/validation-only
    // evidence must never place a paper on an evaluation timeline.
    if (kind === 'dataset' && dataset_role && dataset_role !== 'evaluation') continue;
    const entity = model.index.get(target);
    const paper = model.papers.get(source);
    if (entity?.kind !== kind || !paper || proof?.id !== source || !proof.excerpt?.trim()) continue;
    if (paper.version_id && [proof.version_id, proof.document_version_id].some(v => v && v !== paper.version_id)) continue;

    // An identical dataset can support unrelated tasks. Do not bundle those
    // into a single comparison. Multiple/unknown tasks require manual review.
    const keyed = kind === 'dataset' && !!dataset_role;
    const topics = directions.get(source);
    const topic = keyed && topics?.size === 1 ? [...topics][0] : undefined;
    const identity = keyed ? JSON.stringify([target, topic]) : target;
    let group = byEntity.get(identity);
    if (!group) {
      const suffix = keyed ? ' · ' + (topic ? model.index.get(topic)!.label : '任务待核对') : '';
      group = { id: identity, label: entity.label + suffix,
        comparisonReady: kind === 'topic' || !!topic, proofs: new Map(), papers: [], years: [] };
      byEntity.set(identity, group);
    }
    if (group.proofs.has(source)) continue;
    group.proofs.set(source, proof);
    group.papers.push(paper);
    remaining.delete(source);
  }

  const groups = [...byEntity.values()].sort((a, b) =>
    b.papers.length - a.papers.length || a.label.localeCompare(b.label, 'zh-CN'));
  for (const group of groups) {
    group.papers.sort((a, b) => (a.year ?? Infinity) - (b.year ?? Infinity) || byTitle(a, b));
    for (const paper of group.papers) {
      const last = group.years.at(-1);
      if (last && last.year === paper.year) last.papers.push(paper);
      else group.years.push({ year: paper.year, papers: [paper] });
    }
  }
  const ungrouped = [...model.papers.values()].filter(p => remaining.has(p.id)).sort(byTitle);
  return { groups, ungrouped };
}
