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
  pretrains: '预训练数据', auxiliary: '辅助指标',
};
export interface Paper {
  id: string; title: string; filename: string; year: number | null;
  doi: string; authors: string[]; topics: string[]; tags: string[];
  favorite: boolean; read: boolean; version_id?: string;
}
export type Node = {id: string; kind: Kind; label: string; description: string};
const authorLabels = { first: '第一作者', co_first: '共同第一作者', corresponding: '通讯作者' };
type AuthorRole = keyof typeof authorLabels;
export type Link = {
  id: string; source: string; target: string; label: string; kind: string;
  directed?: boolean; proof?: Source; examples?: Source[]; detail?: string;
  question?: string; question_origin?: string;
  author_roles?: AuthorRole[];
  method_role?: 'proposed';
  dataset_role?: 'evaluation' | 'validation' | 'training' | 'pretraining' | 'unspecified';
  metadata_name?: string;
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
  const links: Link[] = (result.links ?? [])
    .filter(e => papers.has(e.source) && index.has(e.target) && !papers.has(e.target))
    .map(e => {
      if (e.kind !== 'authored') return { ...e, directed: true };
      // Older graph responses only provide the byline. Never infer correspondence from position.
      const first = papers.get(e.source)?.authors?.[0]?.trim().toLowerCase();
      const roles: AuthorRole[] = e.author_roles ??
        (first && first === index.get(e.target)?.label.trim().toLowerCase() ? ['first'] : []);
      return { ...e, directed: false, author_roles: roles,
        label: roles.map(role => authorLabels[role]).join(' / ') || '署名作者' };
    });
  const coreIds = new Set(papers.keys());
  for (const e of links) if (e.kind !== 'mentions') coreIds.add(e.target);
  const pairs: Link[] = result.edges.filter(e => papers.has(e.from) && papers.has(e.to) && e.from !== e.to).map(e => ({
    id: e.id || [e.from, e.kind, e.to].join(':'), source: e.from, target: e.to, kind: e.kind,
    label: relationNames[e.kind] || e.kind, directed: ['citation', 'improves', 'compares'].includes(e.kind),
    proof: e.proof, examples: e.examples, detail: e.details.join('、'),
  }));
  // Derive paper-to-paper links only from matching, evidence-backed roles.
  const byEntity = new Map<string, Link[]>();
  for (const link of links) {
    if (link.dataset_role === 'pretraining') continue;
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
  return { papers, index, nodes, coreIds, pairs, links, all, linkIndex, adjacent };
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
  const questions = n.kind === 'problem' ? model.adjacent.get(n.id)?.map(e => e.question) : [];
  return compact([n.label, n.description, ...(questions ?? []), p?.filename, p?.doi,
    ...(p?.authors || []), ...(p?.tags || [])].join(' ')).includes(compact(query));
}

export function sliceGraph(model: Model, opts: {
  view: View; kinds: Kind[]; relation: string; year: string; selectedIds: string[] | null;
  focus: string; highlight: string[]; showMentions: boolean; showAllAuthors?: boolean;
}) {
  const { view, kinds, relation, year, selectedIds, focus, highlight, showMentions } = opts;
  const allowed = new Set([...model.papers.values()].filter(p =>
    (!year || String(p.year ?? 'unknown') === year) && (!selectedIds || selectedIds.includes(p.id))).map(p => p.id));
  // Filter the paper-author edge, not the person: roles can differ between publications.
  const scope = (e: Link) => allowed.has(e.source) && (!model.papers.has(e.target) || allowed.has(e.target))
    && (e.kind !== 'authored' || opts.showAllAuthors || !!e.author_roles?.length);
  // Count each concept once, and only if a paper in *this* scope establishes
  // its role. An off-screen paper must not promote a mention into a result.
  const facts = model.links.filter(e => e.kind !== 'mentions' && scope(e));
  const authorIds = new Set(facts.filter(e => e.kind === 'authored').map(e => e.target));
  const counts = Object.fromEntries(Object.keys(types).map(k => [k, 0])) as Record<Kind, number>;
  counts.paper = allowed.size;
  for (const id of new Set(facts.map(e => e.target))) counts[model.index.get(id)!.kind]++;
  // The citation atlas owns bibliographic links. A focused Q&A result may
  // still point to its source using the explicit highlight path below.
  const direct = model.pairs.filter(e => ['contrast','improves','compares'].includes(e.kind) && scope(e));
  const candidates = view === 'papers' ? model.pairs.filter(scope) :
    [...facts.filter(e => kinds.includes(model.index.get(e.target)!.kind)), ...direct];
  const filters = [...new Set(candidates.map(e => e.kind))];
  const valid = filters.includes(relation) ? relation : '';
  const wanted = new Set(highlight);
  let links = candidates.filter(e => !valid || e.kind === valid);
  if (view === 'papers' && !valid && !highlight.length) links = groupPairs(links);
  if (highlight.length) {
    links = model.all.filter(e => wanted.has(e.id) && e.kind !== 'mentions' && scope(e));
  } else if (focus) {
    const neighbors = new Set(links.filter(e => e.source === focus || e.target === focus).map(e => other(e, focus)));
    links = links.filter(e => e.source === focus || e.target === focus ||
      (view === 'network' && !model.papers.has(e.target) && neighbors.has(e.target)));
  }
  const ids = new Set<string>();
  if (highlight.length) {
    for (const id of highlight) if (allowed.has(id)) ids.add(id);
  } else if (focus) {
    if (allowed.has(focus)) ids.add(focus);
  } else if (!valid) for (const id of allowed) ids.add(id);
  links.forEach(e => { ids.add(e.source); ids.add(e.target); });
  // Reserve both endpoints together when limiting the graph. Never strand
  // a concept by cutting off the edge that would have introduced it.
  const visible = new Set<string>();
  const visibleLinks: Link[] = [];
  if (ids.size <= 65 && links.length <= 110) {
    ids.forEach(id => visible.add(id));
    visibleLinks.push(...links);
  } else {
    if (focus && ids.has(focus)) visible.add(focus);
    // On dense maps preserve question-to-paper links before filling remaining
    // space with methods, datasets or authors of the first paper.
    const ranked = [...links].sort((a, b) => Number(b.kind === 'addresses') - Number(a.kind === 'addresses'));
    for (const link of ranked) {
      if (visibleLinks.length === 110) break;
      const extra = Number(!visible.has(link.source)) + Number(!visible.has(link.target));
      if (visible.size + extra > 65) continue;
      visible.add(link.source);
      visible.add(link.target);
      visibleLinks.push(link);
    }
    for (const id of ids) if (visible.size < 65 && allowed.has(id)) visible.add(id);
  }
  const limited = visible.size < ids.size || visibleLinks.length < links.length;
  const nodes = [...visible].map(id => model.index.get(id)!);
  // Mentions are an overlay. They cannot supply neighbours, influence the
  // layout, consume a primary edge slot, or add a new node to a focused map.
  const mentions = view !== 'network' || valid ? [] : model.links.filter(e =>
    e.kind === 'mentions' && visible.has(e.source) && visible.has(e.target)
    && (!highlight.length || wanted.has(e.id)));
  const mentionCount = Math.min(mentions.length, 110 - visibleLinks.length);
  if (showMentions) visibleLinks.push(...mentions.slice(0, mentionCount));
  return { nodes, links: visibleLinks, filters, valid, allowed, counts, authorIds, mentionCount, limited };
}
