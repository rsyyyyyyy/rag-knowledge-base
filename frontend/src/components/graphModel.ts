import type { Source } from '../services/api';

export const types = {
  paper: ['论文', '#2563eb'], topic: ['研究方向', '#8054ce'], dataset: ['数据集', '#059669'],
  method: ['技术方法', '#ea7220'], metric: ['评价指标', '#c48c0d'], problem: ['研究问题', '#dc4a55'],
  author: ['作者', '#64748b'],
} as const;
export type Kind = keyof typeof types;
export const relationNames: Record<string, string> = {
  uses: '使用', studies: '研究方向', compares: '对比基线', measures: '评估指标', addresses: '针对问题',
  limitation: '报告局限', mentions: '仅提及', authored: '作者', citation: '引用', shared: '共同术语',
  author: '同名作者', topic: '主题相近（线索）', semantic: '语义相近（线索）', improves: '改进', contrast: '结论差异',
  common: '共用数据集', related: '同一研究方向',
};
export interface Paper {
  id: string; title: string; filename: string; year: number | null;
  doi: string; authors: string[]; topics: string[]; tags: string[];
  favorite: boolean; read: boolean; version_id?: string;
}
export type Node = {id: string; kind: Kind; label: string; description: string};
export type Link = {
  id: string; source: string; target: string; label: string; kind: string;
  directed?: boolean; proof?: Source; examples?: Source[]; detail?: string;
};
type Edge = {
  id: string; from: string; to: string; kind: string; details: string[];
  proof?: Source; examples?: Source[]; weight?: number;
};
export interface Network {
  papers: Paper[]; available: number; edges: Edge[]; entities: Node[]; links: Link[];
  insights?: Record<string, { kind: string; text: string; proof: Source }[]>;
}
export interface Answer {
  answer: string; node_ids: string[]; link_ids: string[]; mode: 'local' | 'ai';
  sources: Source[]; warning?: string;
}

// Only compact local facts carrying the same role and subject. Keep the
// original citation beside each paper, even if many facts cite the same page.
export function answerLines(answer: Pick<Answer, 'answer' | 'mode'>) {
  const lines = answer.answer.split('\n');
  if (answer.mode !== 'local') return lines;
  const groups = new Map<string, string[]>();
  const rendered: (string | (() => string))[] = [];
  for (const line of lines) {
    const match = /^(.+?) · (使用|研究方向|对比基线|评价指标|提及) · (.+?) ((?:\[\d+\])+)$/.exec(line);
    if (!match) { rendered.push(line); continue; }
    const [, paper, role, term, refs] = match;
    const key = role + ' · ' + term;
    const entry = paper + ' ' + refs;
    const group = groups.get(key);
    if (group) { group.push(entry); continue; }
    const papers = [entry];
    groups.set(key, papers);
    const predicate = role === '对比基线' ? '将 ' + term + ' 作为对比基线' :
      role === '评价指标' ? '采用 ' + term + ' 作为评价指标' :
      role === '研究方向' ? '研究' + term : role + '了 ' + term;
    rendered.push(() => papers.join('、') + (papers.length > 1 ? ' 均' : ' ') + predicate + '。');
  }
  return rendered.map(row => typeof row === 'string' ? row : row());
}

const compact = (s: string) => s.toLowerCase().replace(/[\s_-]/g, '');
export function paperName(p: Paper) {
  const file = p.filename.replace(/\.[^.]+$/, '');
  const alias = p.title.match(/^([A-Za-z][A-Za-z0-9-]{2,16})\s*[:：]/)?.[1];
  const name = file && file.length <= 18 ? file : alias || p.title;
  return name.length > 21 ? name.slice(0, 20) + '…' : name;
}

export function prepare(result: Network) {
  const papers = new Map(result.papers.map(p => [p.id, p]));
  const nodes: Node[] = result.papers.map(p => ({
    id: p.id, kind: 'paper', label: paperName(p), description: [p.year, p.title].filter(Boolean).join(' · '),
  }));
  nodes.push(...(result.entities ?? []));
  const index = new Map(nodes.map(n => [n.id, n]));
  const links: Link[] = (result.links ?? []).map(e => ({ ...e, directed: e.kind !== 'authored' }));
  const pairs: Link[] = result.edges.map(e => ({
    id: e.id || [e.from, e.kind, e.to].join(':'), source: e.from, target: e.to, kind: e.kind,
    label: relationNames[e.kind] || e.kind, directed: ['citation', 'improves', 'compares'].includes(e.kind),
    proof: e.proof, examples: e.examples, detail: e.details.join('、'),
  }));
  // Derive paper-to-paper links only from matching, evidence-backed roles.
  const byEntity = new Map<string, Link[]>();
  for (const link of links) {
    if (!link.proof || !(link.kind === 'uses' && index.get(link.target)?.kind === 'dataset' || link.kind === 'studies')) continue;
    if (!byEntity.has(link.target)) byEntity.set(link.target, []);
    byEntity.get(link.target)!.push(link);
  }
  const inferred = new Map<string, Link>();
  for (const [target, matches] of byEntity) {
    const label = index.get(target)!.label;
    for (let i = 0; i < matches.length; i++) {
      for (let j = i + 1; j < matches.length; j++) {
        const a = matches[i], b = matches[j];
        const [left, right] = [a.source, b.source].sort();
        if (left === right || papers.get(left)?.doi && papers.get(left)?.doi === papers.get(right)?.doi) continue;
        const kind = a.kind === 'uses' ? 'common' : 'related';
        const id = [kind, left, right].join(':');
        const prev = inferred.get(id);
        if (prev) {
          prev.detail += '、' + label;
          prev.examples!.push(a.proof!, b.proof!);
        } else inferred.set(id, { id, kind, label: relationNames[kind], source: left, target: right,
          examples: [a.proof!, b.proof!], detail: label });
      }
    }
  }
  pairs.unshift(...inferred.values());
  const all = [...links, ...pairs];
  const linkIndex = new Map(all.map(e => [e.id, e]));
  const adjacent = new Map<string, Link[]>();
  for (const e of all) {
    for (const id of [e.source, e.target]) {
      if (!adjacent.has(id)) adjacent.set(id, []);
      adjacent.get(id)!.push(e);
    }
  }
  return { papers, index, nodes, pairs, links, all, linkIndex, adjacent };
}
export type Model = ReturnType<typeof prepare>;
export type View = 'network' | 'papers' | 'timeline';
export const other = (link: Link, id: string) => link.source === id ? link.target : link.source;
export const isClue = (link: Link) => link.kind === 'semantic' || link.kind === 'topic';
export const samePair = (a: Link, b: Link) =>
  (a.source === b.source && a.target === b.target) || (a.source === b.target && a.target === b.source);

// Keep the original ids and directions in the inspector. A similarity score
// alone should never be drawn as an established link in the default view.
function groupPairs(links: Link[]) {
  const priorities = ['citation', 'improves', 'compares', 'contrast', 'common', 'related', 'author', 'shared'];
  const groups = new Map<string, Link[]>();
  for (const link of links) {
    if (isClue(link)) continue;
    const key = JSON.stringify([link.source, link.target].sort());
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(link);
  }
  return Array.from(groups.values(), group => {
    const rank = (e: Link) => priorities.includes(e.kind) ? priorities.indexOf(e.kind) : priorities.length;
    const main = group.reduce((a, b) => rank(a) <= rank(b) ? a : b);
    return group.length === 1 ? main : { ...main, label: main.label + ' +' + (group.length - 1) };
  });
}
export function matches(model: Model, n: Node, query: string) {
  const p = model.papers.get(n.id);
  return compact([n.label, n.description, p?.filename, p?.doi, ...(p?.authors || []), ...(p?.tags || [])].join(' ')).includes(compact(query));
}

export function sliceGraph(model: Model, opts: {
  view: View; kinds: Kind[]; relation: string; year: string; selectedIds: string[] | null;
  focus: string; highlight: string[]; showMentions: boolean;
}) {
  const { view, kinds, relation, year, selectedIds, focus, highlight, showMentions } = opts;
  const allowed = new Set([...model.papers.values()].filter(p =>
    (!year || String(p.year ?? 'unknown') === year) && (!selectedIds || selectedIds.includes(p.id))).map(p => p.id));
  const scope = (e: Link) => allowed.has(e.source) && (!model.papers.has(e.target) || allowed.has(e.target));
  const direct = model.pairs.filter(e => ['citation','contrast','improves','compares'].includes(e.kind));
  const candidates = (view === 'papers' ? model.pairs :
    [...model.links.filter(e => kinds.includes(model.index.get(e.target)!.kind) && (showMentions || e.kind !== 'mentions')), ...direct]).filter(scope);
  const filters = [...new Set(candidates.map(e => e.kind))];
  const valid = filters.includes(relation) ? relation : '';
  const wanted = new Set(highlight);
  let links = candidates.filter(e => !valid || e.kind === valid);
  if (view === 'papers' && !valid && !highlight.length) links = groupPairs(links);
  if (highlight.length) {
    links = model.all.filter(e => wanted.has(e.id) && scope(e));
  } else if (focus) {
    const neighbors = new Set(links.filter(e => e.source === focus || e.target === focus).map(e => other(e, focus)));
    links = links.filter(e => e.source === focus || e.target === focus ||
      (view === 'network' && !model.papers.has(e.target) && neighbors.has(e.target)));
  }
  const ids = new Set<string>();
  if (highlight.length) {
    for (const id of highlight) if (model.index.has(id) && (!model.papers.has(id) || allowed.has(id))) ids.add(id);
  } else if (focus && (!model.papers.has(focus) || allowed.has(focus))) ids.add(focus);
  else if (!valid) for (const id of allowed) ids.add(id);
  links.forEach(e => { ids.add(e.source); ids.add(e.target); });
  // Keep both ends of a relation together when the entire library will not fit.
  const visible = ids.size <= 65 ? [...ids] : [...new Set([
    ...(focus && ids.has(focus) ? [focus] : []), ...links.flatMap(e => [e.source, e.target]), ...ids,
  ])].slice(0, 65);
  const visibleSet = new Set(visible);
  const visibleNodes = visible.map(id => model.index.get(id)!);
  const visibleLinks = links.filter(e => visibleSet.has(e.source) && visibleSet.has(e.target)).slice(0, 110);
  return { nodes: visibleNodes, links: visibleLinks, filters, valid, allowed,
    limited: visibleNodes.length < ids.size || visibleLinks.length < links.length };
}
