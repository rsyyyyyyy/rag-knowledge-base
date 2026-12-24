// Keep the PDF's navigation destinations, using parsed headings for printed numbering.
export type ReaderEntry = {
  title: string; pageIndex: number; level: number; destination?: { x?: number; y?: number };
};
const prefix = /^(?:\d+(?:\.\d+)*|[IVXLCDM]+)[.)、．:]?\s+/i;
const clean = (s: string) => s.trim().replace(/\s+/g, ' ');
const bare = (s: string) => clean(s).replace(prefix, '');
const key = (s: string) => bare(s).toLowerCase().replace(/[^\p{L}\p{N}]/gu, '');
const abstract = (s: string) => /^(abstract|摘要|中文摘要|英文摘要)$/.test(key(s));
export const references = (s: string) =>
  /^(references?|bibliography|works cited|literature cited|参考\s*文献)(?:\s*[:：.]|\s*\[\d+\])?$/i.test(bare(s));
const appendix = (s: string) => /^(?:appendix|appendices|supplementary materials?|附录|附錄)(?:\b|\s|$)/i.test(bare(s));
export function displayHeading(s: string) {
  return abstract(s) || references(s) ? bare(s) : clean(s);
}

export function mainSections<T extends { title: string }>(rows: T[]): T[] {
  const end = rows.findIndex(item => references(item.title));
  const extra = rows.findIndex(item => appendix(item.title));
  const stop = extra < 0 ? end : end < 0 ? extra : Math.min(extra, end);
  if (stop < 0) return rows;
  return [...rows.slice(0, stop), ...(end < 0 ? [] : [rows[end]])];
}

export function readerOutline(bookmarks: ReaderEntry[], parsed: ReaderEntry[]) {
  const generated = mainSections(parsed).map(item => ({
    ...item, title: displayHeading(item.title), level: Math.max(0, item.level - 1),
  }));
  const printedRef = generated.find(item => references(item.title));
  const printedAbstract = generated.find(item => abstract(item.title));
  const pdf = mainSections(bookmarks);
  const end = pdf.find(item => references(item.title)) ?? printedRef;
  const postRef = parsed.slice(parsed.findIndex(r => references(r.title)) + 1);
  const appendixTitles = new Set(printedRef ? postRef.map(r => key(r.title.replace(/^[A-Z](?:\.\d+)*\s+/, ''))) : []);
  // Only prefer bookmarks when they cover the main text. Front matter alone isn't an outline.
  const body = pdf.filter(b => !references(b.title) && !abstract(b.title) &&
    (!end || b.pageIndex < end.pageIndex || (b.pageIndex === end.pageIndex && !appendixTitles.has(key(b.title)))));
  const printedBody = generated.filter(g => !abstract(g.title) && !references(g.title));
  const reliable = body.length > 0 && (!printedBody.length ||
    (body.length >= 3 && body.some(item => generated.some(g => key(item.title) === key(g.title))) &&
      body.length * 2 >= printedBody.length));
  const result: ReaderEntry[] = [];
  if (reliable) {
    const summary = pdf.find(b => abstract(b.title)) ?? printedAbstract;
    if (summary) result.push({ ...summary, level: 0, title: displayHeading(summary.title) });
    const numbers: number[] = [];
    for (const b of body) {
      const match = generated.find(g => Math.abs(g.pageIndex - b.pageIndex) <= 1 &&
        key(g.title) === key(b.title));
      const original = clean(b.title);
      const printed = match?.title.match(/^\d+(?:\.\d+)*[.)]?\s+/)?.[0].trim().replace(/[.)]$/, '');
      const own = original.match(/^\d+(?:\.\d+)*[.)]?\s+/)?.[0].trim().replace(/[.)]$/, '');
      const level = b.level;
      const id = own || printed;
      let title = original;
      if (id) {
        numbers.splice(0, numbers.length, ...id.split('.').map(Number));
        if (!own) title = id + ' ' + original;
      } else if (level > 0 && numbers.length >= level) {
        // Infer a missing child number from printed siblings in a numbered series.
        const seq = [...numbers.slice(0, level), (numbers[level] ?? 0) + 1];
        const next = generated.find(g => g.title.startsWith([...seq.slice(0, level),seq[level]+1].join('.')+' '));
        const parent = numbers.slice(0, level).join('.') + '.';
        const sibling = generated.some(g => g.title.startsWith(parent) && g.pageIndex <= b.pageIndex);
        if (sibling && (next ? next.pageIndex >= b.pageIndex : /^RQ\d+\b/i.test(original))) {
          title = seq.join('.') + ' ' + original;
          numbers.splice(0, numbers.length, ...seq);
        }
      } else numbers.length = 0;
      result.push({ ...b, title });
    }
    if (end) result.push({ ...end, title: displayHeading(end.title), level: 0 });
  } else {
    for (const row of generated.length ? generated : pdf) {
      const b = pdf.find(b => key(b.title) === key(row.title) && Math.abs(b.pageIndex-row.pageIndex) <= 1);
      result.push({ ...row, title: displayHeading(row.title), pageIndex: b?.pageIndex ?? row.pageIndex, destination: b?.destination });
    }
    if (end && !result.some(r => references(r.title))) result.push({ ...end, title: displayHeading(end.title), level: 0 });
  }
  return result.filter((item, i) => i === result.findIndex(r => r.pageIndex === item.pageIndex && key(r.title) === key(item.title)));
}

export function readableSections<T extends { title: string; heading_detected: number | boolean; page_start: number | null }>(
  sections: T[], outline: ReaderEntry[],
): T[] {
  const main = mainSections(sections).filter(s => s.heading_detected || s.title !== '正文');
  if (!outline.length) return main;
  // Summaries must use actual database IDs, never inferred bookmark IDs.
  const linked = main.filter(s => outline.some(o => key(o.title) === key(s.title) &&
    (s.page_start == null || Math.abs(o.pageIndex - s.page_start) <= 1)));
  return linked.length ? linked : main;
}
