import type { Root, RootContent } from 'mdast';
import type { Source } from './services/api';

export function citationNumberFromHref(href?: string) {
  const match = /^#evidence-([1-9]\d{0,5})$/.exec(href ?? '');
  return match ? Number(match[1]) : undefined;
}

// Preserve offsets when excluding quoted link syntax, inline code and fenced
// examples. A pasted paper's own [2] must never become a workspace link.
export function citationProse(body: string) {
  let fence = '';
  const blank = (s: string) => ' '.repeat(s.length);
  return body.replace(/[^\r\n]+/g, line => {
    const delimiter = /^ {0,3}(\x60{3,}|~{3,})/.exec(line)?.[1];
    if (fence) {
      if (delimiter?.startsWith(fence) && line.trim() === delimiter) fence = '';
      return blank(line);
    }
    if (delimiter) { fence = delimiter; return blank(line); }
    return line.replace(/(?<![\\\x60])(\x60+)(?!\x60).*?(?<!\x60)\1(?!\x60)/g, blank)
      .replace(/\\\[[^\]\n]*\]\(#evidence-[^)\n]*\)/g, blank);
  });
}

export const anchor = /(?<![\\!])\[([1-9]\d{0,5})\]\(#evidence-([1-9]\d{0,5})\)/g;

export function activeCitations(body: string, sources: Source[], keepAttachments = false) {
  const prose = citationProse(body);
  const numbers = new Set<number>();
  const indexed = sources.flatMap(s => s.citation_number == null ? [] : [s.citation_number]);
  const available = new Set(indexed);
  let error = indexed.length !== available.size ? '原文引用编号重复。' : '';
  for (const [,label, id] of prose.matchAll(anchor)) {
    if (label !== id || !available.has(Number(id))) {
      error ||= '引用 [' + label + '] 无法对应原文，请修正或删除该链接。';
    } else numbers.add(Number(id));
  }
  if (/\]\(\s*<?#evidence-/i.test(prose.replace(anchor, ''))) {
    error ||= '引用链接不完整，请检查 #evidence- 附近的内容。';
  }
  const active = sources.filter(s => s.citation_number == null ? keepAttachments : numbers.has(s.citation_number));
  if (active.some(s => s.version_id && s.document_version_id && s.version_id !== s.document_version_id)) {
    error ||= '同一条引用的原文版本不一致，请重新选择该片段。';
  }
  return { error, sources: active };
}

export function remarkCitationLinks(numbers: ReadonlySet<number>) {
  return (tree: Root) => {
    function walk(node: Root | RootContent) {
      if (node.type === 'link' || node.type === 'linkReference' || !('children' in node)) return;
      const children = node.children as RootContent[];
      for (const [index, child] of children.entries()) {
        if (child.type === 'link' && /^#evidence-/i.test(child.url)) {
          const n = citationNumberFromHref(child.url);
          const label = child.children[0];
          if (!n || child.children.length !== 1 || label?.type !== 'text' || label.value !== String(n)) {
            children[index] = { type: 'text', value: '[引用编号不匹配]' };
          }
        } else walk(child);
      }

      // A citation can recur later in the answer. Deduplicate only within a
      // contiguous group of citations attached to the same statement.
      const seen = new Set<number>();
      let separator: RootContent | undefined;
      const deduplicated: RootContent[] = [];
      for (const child of children) {
        const number = child.type === 'link' ? citationNumberFromHref(child.url) : undefined;
        if (number !== undefined && numbers.has(number)) {
          if (!seen.has(number)) {
            if (separator) deduplicated.push(separator);
            deduplicated.push(child);
            seen.add(number);
          }
          separator = undefined;
        } else if (seen.size && child.type === 'text' && /^[ \t,，、]+$/.test(child.value) && !separator) {
          separator = child;
        } else {
          if (separator) deduplicated.push(separator);
          separator = undefined;
          seen.clear();
          deduplicated.push(child);
        }
      }
      if (separator) deduplicated.push(separator);
      children.splice(0, children.length, ...deduplicated);
    }
    walk(tree);
  };
}
