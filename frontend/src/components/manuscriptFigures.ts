import { mermaidSource, restoreDiagram } from './paperDiagram.ts';
import { fromMarkdown } from 'mdast-util-from-markdown';
import { layoutArchitecture, type Architecture } from './architectureLayout.ts';

// Keep the document portable and editable. Both diagram formats store the same
// small graph in Markdown, without bitmap data, local file paths or live URLs.
export function figureMarkdown(graph: Architecture) {
  return ['\x60\x60\x60mermaid', mermaidSource(graph, true), '\x60\x60\x60'].join('\n');
}

// Earlier TikZ exports either used node IDs or absolute drawing coordinates.
// Recover the latter only when each endpoint matches a unique attachment port.
function legacyTikz(code: string) {
  const text = code.split(/\r?\n/);
  if (text[0] !== '% Compile with XeLaTeX' || !code.includes('\\begin{tikzpicture}')) return;
  const nodes = text.filter(line => line.startsWith('\\node'));
  const lines = text.filter(line => line.startsWith('\\draw'));
  if (nodes.length > 16 || lines.length > 32) return;
  if (nodes.every(s => /^\\node\[box\] .* \(N\d+\) \{[^{}]+\};$/.test(s)) &&
      lines.every(s => /^\\draw\[->,thick\] \(N\d+\) to\[(?:bend left=35)?\] \(N\d+\);$/.test(s))) {
    return layoutArchitecture(code);
  }
  const parts: string[] = [];
  const boxes: { id: string; x: number; y: number; w: number; h: number }[] = [];
  for (const node of nodes) {
    const m = /^\\node\[box,minimum width=([\d.]+)pt,minimum height=([\d.]+)pt\] \((N\d+)\) at \(([\d.]+),(-?[\d.]+)\) \{([^{}]+)\};$/.exec(node);
    if (!m) return;
    const [,w,h,id,x,y,label] = m;
    boxes.push({id, x: +x, y: +y, w: +w / .72, h: +h / .72});
    parts.push(id + '["' + label.replaceAll('\\\\', '').replaceAll('\\_', '_') + '"]');
  }
  function endpoint(m?: RegExpMatchArray) {
    if (!m) return;
    const hits = boxes.filter(b => Math.abs(+m[1] - b.x) < b.w / 2 &&
      Math.abs(Math.abs(+m[2] - b.y) - b.h / 2 - 1) < .01);
    return hits.length === 1 ? hits[0].id : undefined;
  }
  for (const line of lines) {
    const points = [...line.matchAll(/\(([\d.]+),(-?[\d.]+)\)/g)];
    const start = endpoint(points[0]), end = endpoint(points.at(-1));
    if (!start || !end) return;
    parts.push(start + ' --> ' + end);
  }
  return readMermaid(parts);
}

function readMermaid(lines: string[]) {
  const ids = new Set<string>();
  for (const line of lines) {
    const node = /^(N\d{1,3})\["([^"]{1,50})"\]$/u.exec(line);
    if (!node) {
      if (!/^N\d{1,3} --> N\d{1,3}$/.test(line)) return;
      continue;
    }
    if (ids.has(node[1]) || !node[2].trim()) return;
    ids.add(node[1]);
  }
  return layoutArchitecture(lines.join('\n'));
}

function readFigure(lang: string, code: string) {
  if (code.length > 50000) return;
  try {
    if (lang === 'latex' || lang === 'tikz') return legacyTikz(code);
    if (lang !== 'mermaid') return;
    const lines = code.split(/\r?\n/).map(l => l.trim()).filter(Boolean);
    const header = lines.shift();
    if (header !== 'flowchart TD' && header !== 'flowchart LR') return;
    if (lines.at(-1)?.startsWith('%% nexus-v1 ')) {
      return restoreDiagram(lines, header === 'flowchart LR' ? 'LR' : 'TB');
    }
    if (header === 'flowchart TD') return readMermaid(lines);
  } catch {
    // Invalid or hand-edited snippets stay visible as ordinary code.
    return;
  }
}

export function manuscriptFigures(body: string) {
  if (!/(?:\x60{3}|~~~)\s*(?:mermaid|latex|tikz)/.test(body)) return [];
  return fromMarkdown(body).children.flatMap(node => {
    if (node.type !== 'code' || !node.lang || node.meta || !node.position) return [];
    const { start, end } = node.position;
    if (start.offset === undefined || end.offset === undefined) return [];
    const raw = body.slice(start.offset, end.offset);
    if (!/\n[ \t]*(?:\x60{3,}|~{3,})[ \t]*$/.test(raw)) return [];
    const graph = readFigure(node.lang, node.value);
    return graph ? [{ graph, first: start.line, last: end.line, start: start.offset, end: end.offset }] : [];
  });
}

export function prepareWordFigures(body: string, title: string) {
  const figures = manuscriptFigures(body);
  let prefix = 'NEXUSFIGURE';
  while (body.includes(prefix) || title.includes(prefix)) prefix += 'X';
  let cursor = 0, markdown = '';
  const images = figures.map(({ start, end, graph }, i) => {
    const marker = prefix + (i + 1) + 'END';
    markdown += body.slice(cursor, start) + marker;
    cursor = end;
    return { graph, marker };
  });
  return { markdown: markdown + body.slice(cursor), images };
}
