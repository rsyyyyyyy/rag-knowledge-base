import type { Document, Source } from '../services/api';
import { anchor, activeCitations, citationProse } from '../citationLinks.ts';
import { combineOrigins, statusLabel, type Provenance } from '../services/provenance.ts';
import { manuscriptFigures } from './manuscriptFigures.ts';
import { tikzPicture } from './architectureLayout.ts';

export interface Manuscript extends Provenance {
  body: string;
  sources: Source[];
}
const paperVersion = (s: Source) => s.version_id || s.document_version_id;
const paperKey = (s: Source) => JSON.stringify([s.id, paperVersion(s), s.id === 'attachment' ? [s.filename, s.sourceUrl] : null]);
const citeKey = (s: Source) => JSON.stringify([paperKey(s), s.chunk_id, s.page_index, s.excerpt, s.rects]);

/** Never let a section's [1] silently point to the first paper in an older section. */
function mergeCitations(existing: Manuscript, section: Manuscript): Manuscript {
  const part = citedText(section);
  // A broken reference in the old text must not acquire a new target when a
  // section is added. It can still be edited while inserting a figure.
  const active = activeCitations(existing.body, existing.sources);
  if (part.sources.length && active.error) throw new Error(active.error);
  const sources = [...(active.error ? existing.sources : active.sources)];
  const remap = new Map<number, number>();
  let last = Math.max(0, ...sources.map(s => s.citation_number || 0));
  const byKey = new Map(sources.map(s => [citeKey(s), s.citation_number]));
  for (const source of part.sources) {
    if (!source.citation_number) continue;
    const key = citeKey(source);
    let n = byKey.get(key);
    if (!n) {
      if (last >= 999999) throw new Error('引用编号已超出范围，请检查原有引用。');
      n = ++last;
      sources.push({ ...source, citation_number: n });
      byKey.set(key, n);
    }
    remap.set(source.citation_number, n);
  }
  const prose = citationProse(section.body);
  const text = section.body.replace(anchor, (raw, label, id, offset) => {
    if (prose[offset] !== '[') return raw;
    const n = remap.get(Number(id));
    if (!n || label !== id) throw new Error('新段落的引用缺少对应原文，请检查来源。');
    return '[' + n + '](#evidence-' + n + ')';
  });
  const status = existing.body.trim() ? combineOrigins(existing, section) : section;
  return { body: text, sources, warnings: status.warnings, edited: status.edited, generation: status.generation };
}

function checkSize(draft: Manuscript) {
  if (draft.body.length > 100000 || draft.sources.length > 100) throw new Error('单篇最多 10 万字、100 个引文片段，请分篇保存。');
  return draft;
}

export function appendSection(existing: Manuscript, section: Manuscript): Manuscript {
  const merged = mergeCitations(existing, section);
  const body = [existing.body.trimEnd(), merged.body.trim()].filter(Boolean).join('\n\n');
  return checkSize({ ...merged, body });
}

export function citedText(draft: Manuscript): Manuscript {
  const { error, sources } = activeCitations(draft.body, draft.sources);
  if (error) throw new Error(error);
  return { ...draft, sources };
}

const headings = {
  abstract: ['摘要', 'abstract'],
  introduction: ['引言', '绪论', 'introduction'],
  related: ['相关工作', '相关研究', '文献综述', 'related work', 'related works', 'literature review'],
  methods: ['研究方法', '方法', 'methods', 'method', 'methodology', 'research methods'],
  experiment: ['实验设计', '实验设置', 'experimental design', 'experimental setup'],
  results: ['结果与讨论', '实验结果与讨论', '结果分析与讨论', 'results and discussion', 'results & discussion'],
  conclusion: ['结论与展望', '结论', '总结与展望', 'conclusion', 'conclusions', 'conclusion and future work', 'conclusions and future work'],
};

function chapterKey(label: string) {
  const name = label.toLowerCase().trim()
    .replace(/^(?:第[零一二三四五六七八九十百\d]+[章节]|[一二三四五六七八九十]+[、.．]|(?:\d+\.)*\d+(?:[、.．]|\s))\s*/, '')
    .replace(/[：:]\s*$/, '').replace(/\s+/g, ' ');
  return Object.entries(headings).find(([, titles]) => titles.includes(name))?.[0];
}

// Only consider Markdown headings outside fenced code. Stop at the next
// heading, so filling a chapter also preserves any hand-written subsections.
function chapters(body: string) {
  const sections: {label: string; start: number; end: number; content: number}[] = [];
  let fence = '';
  for (const line of body.matchAll(/^([^\r\n]*)(?:\r?\n|$)/gm)) {
    const text = line[1];
    const delimiter = /^ {0,3}(\x60{3,}|~{3,})/.exec(text)?.[1];
    if (fence) {
      if (delimiter?.startsWith(fence) && text.trim() === delimiter) fence = '';
      continue;
    }
    if (delimiter) { fence = delimiter; continue; }
    const heading = /^ {0,3}#{1,6}[ \t]+(.+?)\s*$/.exec(text);
    if (!heading) continue;
    const previous = sections.at(-1);
    if (previous) previous.end = line.index;
    sections.push({ label: heading[1].replace(/\s+#+$/, ''), start: line.index,
      content: line.index + text.length, end: body.length });
  }
  return sections;
}

function uniqueChapter(body: string, label: string) {
  const key = chapterKey(label);
  if (!key) return;
  const matches = chapters(body).filter(s => chapterKey(s.label) === key);
  return matches.length === 1 ? matches[0] : undefined;
}

// The snapshot is kept only in the editor. Saved notes and manually written
// text have no trusted snapshot and always get a preview before replacement.
export function chapterTarget(draft: {body: string; outline?: string}, label: string) {
  const range = uniqueChapter(draft.body, label);
  if (!range) return;
  const outline = draft.outline ?? '';
  const original = uniqueChapter(outline, label);
  const current = draft.body.slice(range.content, range.end).trim();
  const untouched = !!original && current === outline.slice(original.content, original.end).trim();
  return { ...range, untouched: untouched || !current || /^(待补充。?|To be completed\.?)$/i.test(current) };
}

export function matchingSection(existing: Manuscript, section: Manuscript) {
  const incoming = chapters(section.body);
  if (incoming.length !== 1 || incoming[0].start !== 0) return;
  const text = section.body.slice(incoming[0].content).trim();
  const range = uniqueChapter(existing.body, incoming[0].label);
  if (range && text) return { ...range, text };
}

export function replaceSection(existing: Manuscript, section: Manuscript) {
  const range = matchingSection(existing, section);
  if (!range) throw new Error('未找到唯一的对应章节，已保留原稿。');
  const before = existing.body.slice(0, range.content);
  const after = existing.body.slice(range.end);
  const old = existing.body.slice(range.content, range.end);
  const newline = existing.body.includes('\r\n') ? '\r\n' : '\n';
  const gap = newline.repeat(2);
  const leading = old.trim() ? old.match(/^\s*/)?.[0] : gap;
  const trailing = old.trim() ? old.match(/\s*$/)?.[0] : after ? gap : '';
  const inserted = mergeCitations(existing, { ...section, body: range.text });
  const body = before + (leading || gap) + inserted.body.replace(/\r?\n/g, newline) + (trailing || '') + after;
  return checkSize(citedText({ ...inserted, body }));
}

export function bibliography(docs: Document[], sources: Source[]) {
  const entries = new Map(docs.map(d => [d.id, d.metadata]));
  const papers = [...new Map(sources.map(s => [paperKey(s), s])).values()];
  return papers.map((s, i) => {
    const metadata = entries.get(s.id);
    const version = paperVersion(s);
    const multi = papers.some(p => p.id === s.id && paperKey(s) !== paperKey(p));
    // Old clients may not have reported an active version. Never reuse today's
    // metadata across different versions of the same document.
    const m = metadata && ('version_id' in metadata ? metadata.version_id === version : !multi)
      ? metadata : undefined;
    const title = String(m?.title || s.filename);
    const authors = Array.isArray(m?.authors) && m.authors.length ? m.authors.map(String)
      : String(m?.author || '').split(/[、;；]/).map(x => x.trim()).filter(Boolean);
    const year = /^\d{4}$/.test(String(m?.year)) ? String(m?.year) : '';
    const venue = String(m?.venue || '');
    const doi = String(m?.doi || '').replace(/^https?:\/\/(?:dx\.)?doi\.org\//i, '');
    const note = (multi || !m) && version ? '版本 ' + version.slice(0, 12) : '';
    const ref = [authors.join(', '), title, venue, year, doi ? 'DOI: ' + doi : '', note].filter(Boolean).join('. ');
    const markers = sources.filter(source => paperKey(source) === paperKey(s)).map(source => source.citation_number).join(', ');
    return { markers, id: s.id, identity: paperKey(s), key: 'ref' + (i + 1), ref, title, authors, year, venue, doi, note,
      incomplete: !m?.title || !authors.length || !year };
  });
}

type Entries = ReturnType<typeof bibliography>;
const escapes: Record<string,string> = {
  '\\': '\\textbackslash{}', '^': '\\textasciicircum{}', '~': '\\textasciitilde{}',
};
function tex(text: string) {
  return text.replace(/[\\{}#$%&_^~]/g, c => escapes[c] || '\\' + c);
}

export function bibtex(entries: Entries, status?: Provenance) {
  const notices = status ? [statusLabel(status, !!entries.length), ...(status.warnings || [])]
    .map(w => '% ' + w.replace(/\s+/g, ' ') + '\n').join('') : '';
  return notices + entries.map(p => {
    const fields = { title: p.title, author: p.authors.join(' and '), year: p.year, howpublished: p.venue, doi: p.doi, note: p.note };
    return '@misc{' + p.key + ',\n' + Object.entries(fields).filter(([, value]) => value)
      .map(([k,v]) => '  ' + k + ' = {' + tex(v.replace(/\s+/g, ' ')) + '}').join(',\n') + '\n}';
  }).join('\n\n') + '\n';
}

export function withReferences(body: string, entries: Entries) {
  if (!entries.length) return body;
  return body + '\n\n## 参考文献\n\n' + entries.map(p => '- [' + p.markers + '] ' + p.ref).join('\n');
}

/** Self-contained XeLaTeX; treat model text and pasted code as data, never raw TeX. */
export function latex(title: string, draft: Manuscript, entries: Entries) {
  const links = new Map(draft.sources.map(s => [s.citation_number, s]));
  const keys = new Map(entries.map(p => [p.identity, p.key]));
  function prose(text: string) {
    let result = '', cursor = 0;
    for (const match of citationProse(text).matchAll(anchor)) {
      const s = links.get(Number(match[2]));
      if (!s || !keys.has(paperKey(s))) continue;
      result += tex(text.slice(cursor, match.index)) + '\\cite' +
        (s.page_index == null ? '' : '[p.~' + (s.page_index + 1) + ']') + '{' + keys.get(paperKey(s)) + '}';
      cursor = match.index + match[0].length;
    }
    return result + tex(text.slice(cursor));
  }
  const figures = new Map(manuscriptFigures(draft.body).map(f => [f.first, f]));
  const output = ['% XeLaTeX (compile twice)', '\\documentclass[UTF8]{ctexart}', '\\usepackage[margin=25mm]{geometry}',
    ...(figures.size ? ['\\usepackage{tikz,graphicx}'] : []),
    '\\usepackage{tabularx}', '\\setlength{\\emergencystretch}{3em}', '\\title{' + tex(title) + '}',
    '\\author{}', '\\date{}', '\\begin{document}', '\\maketitle'];
  for (const notice of [statusLabel(draft, !!entries.length), ...(draft.warnings || [])]) {
    output.push('\\noindent ' + tex(notice) + '\\par');
  }
  let code = false, table = 0;
  function finishTable() {
    if (table) output.push('\\end{tabularx}\\par');
    table = 0;
  }
  const lines = draft.body.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const figure = figures.get(i + 1);
    if (figure) {
      finishTable();
      // Rebuild from validated geometry and sanitized labels, never copy raw TeX.
      const { graph } = figure;
      const width = Math.min(.94, 1.26 * graph.width / graph.height, graph.width / 620);
      output.push('\\begin{center}', '\\resizebox{' + width.toFixed(3) + '\\linewidth}{!}{%',
        tikzPicture(graph), '}', '\\end{center}');
      i = figure.last - 1;
      continue;
    }
    const row = !code && /^\|.*\|$/.test(line.trim()) ? line.trim().slice(1,-1).split(/(?<!\\)\|/) : [];
    if (row.length >= 2 && row.length <= 10) {
      if (row.every(v => /^\s*:?-+:?\s*$/.test(v))) continue;
      if (table !== row.length) {
        finishTable();
        table = row.length;
        output.push('\\par\\noindent\\begin{tabularx}{\\linewidth}{' + 'X'.repeat(table) + '}\\hline');
      }
      output.push(row.map(s => prose(s.trim())).join(' & ') + ' \\\\ \\hline');
      continue;
    }
    finishTable();
    if (/^\s*\x60{3}/.test(line)) { code = !code; continue; }
    if (!line.trim()) continue;
    if (code) { output.push('\\noindent\\texttt{' + tex(line) + '}\\par'); continue; }
    const heading = /^(#{1,6})\s+(.+)$/.exec(line);
    if (heading) output.push('\\' + 'sub'.repeat(Math.min(2, Math.max(0, heading[1].length - 2))) + 'section*{' + prose(heading[2]) + '}');
    else output.push(prose(line.replace(/\*\*([^*]+)\*\*/g, '$1')) + '\\par');
  }
  finishTable();
  if (entries.length) output.push('\\begin{thebibliography}{99}', ...entries.map(
    p => '\\bibitem{' + p.key + '} ' + tex(p.ref)), '\\end{thebibliography}');
  return output.join('\n') + '\n\\end{document}\n';
}

export function downloadText(name: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name.replace(/[\\/:*?"<>|]/g, '_');
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 30000);
}
