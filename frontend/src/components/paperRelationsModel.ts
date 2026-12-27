import type { OnlinePaper, Source } from '../services/api';

export type Seed = {
  id: string; title: string; filename: string; doi: string; year: number | null;
  work_id?: string | null; choices?: OnlinePaper[];
};
export type Plan = {
  token: string;
  seeds: Seed[];
  groups: { ids: string[]; name: string; query: string }[];
  queries: string[]; reference_dois: string[];
};
export type Reason = {
  seed_id: string; kind: string; label: string; detail: string; proof?: Source;
  ids?: string[]; examples?: Source[];
};
export type Candidate = OnlinePaper & {relations: Reason[]; venue?: string};
export type Expansion = Plan & {candidates: Candidate[]; warnings: string[]; total: number};
export type Query = {document_ids?: string[]; external_id?: string; query?: string; confirmed?: Record<string,string>; plan_token?: string};

const links = ['reference', 'cited', 'shared'];
export const isClue = (kind: string) => !links.includes(kind);
const labels: Record<string,string> = {
  reference: '种子引用了候选论文',
  cited: '候选论文引用了种子',
  shared: '共同参考文献',
};
export const relationLabel = (r: Reason) => labels[r.kind] ?? r.label;

// Recompute the partition for the visible seeds. Only bibliographic records
// can produce wires. A candidate with multiple signals still has a single card.
export function filteredResults(items: Candidate[], ids: string[], category: string) {
  const selected = new Set(ids);
  return items.flatMap(item => {
    const visible = item.relations.filter(r => selected.has(r.seed_id));
    const citations = visible.filter(r => !isClue(r.kind));
    const clues = visible.filter(r => isClue(r.kind));
    if (category === 'clues') {
      return !citations.length && clues.length ? [{...item, relations: clues, supplementary: [] as Reason[]}] : [];
    }
    const relations = category === 'all' ? citations : citations.filter(r => r.kind === category);
    return relations.length ? [{...item, relations, supplementary: clues}] : [];
  });
}

export function cardLabels(relations: Reason[]) {
  const labels: string[] = [];
  for (const kind of links) {
    const count = new Set(relations.filter(r=>r.kind === kind).map(r=>r.seed_id)).size;
    if (count) labels.push(kind === 'reference' ? '被 '+count+' 篇种子引用' :
      kind === 'cited' ? '引用 '+count+' 篇种子' : '与 '+count+' 篇种子有共同参考文献');
  }
  return labels.length ? labels : [...new Set(relations.map(r => r.label))];
}
