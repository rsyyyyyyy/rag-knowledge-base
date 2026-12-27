import test from 'node:test';
import assert from 'node:assert/strict';
import { fromMarkdown } from 'mdast-util-from-markdown';
import { activeCitations, citationNumberFromHref, remarkCitationLinks } from '../src/citationLinks.ts';
import { appendSection, bibliography, bibtex, citedText, latex, replaceSection } from '../src/components/manuscript.ts';
import { statusLabel } from '../src/services/provenance.ts';

const source = (n, version) => ({
  id: 'bridge', filename: 'Mechanics.pdf', excerpt: '加载试验', citation_number: n, version_id: version,
});
const old = { body:'## 方法\n加载 [1](#evidence-1)', sources:[source(1, 'old')],
  warnings:['草稿待确认'], generation:'local', edited:true };
const fresh = { body:'## 结论\n结果 [1](#evidence-1)', sources:[source(1, 'new')],
  warnings:['部分结果未给出'], generation:'model' };

test('only canonical local anchors are connected, even when the same number appears in a paper', () => {
  const md = '参考文献 [2] \\[2\\] 【2】 [ID:2] [证据 2] [2](https://example.test/#evidence-2) [1](#evidence-2) [2](#evidence-2)';
  const tree = fromMarkdown(md);
  remarkCitationLinks(new Set([1, 2]))(tree);
  const children = tree.children[0].children;
  const workspaceLinks = children.filter(n => n.type === 'link' && citationNumberFromHref(n.url));
  assert.equal(workspaceLinks.length, 1);
  assert.equal(workspaceLinks[0].children[0].value, '2');
  assert.match(children[0].value, /\[2\] \[2\] 【2】/);
  assert.ok(children.some(n => n.value === '[引用编号不匹配]'));
  assert.equal(citationNumberFromHref('https://example.org/#evidence-2'), undefined);
});

test('merging preserves version identity in every bibliography and does not borrow recent metadata', () => {
  const merged = appendSection(old, fresh);
  const docs = [{ id:'bridge', metadata:{ title:'New study', authors:['River'], year:2026, version_id:'new' } }];
  const entries = bibliography(docs, merged.sources);
  assert.equal(entries.length, 2);
  assert.deepEqual(entries.map(p => p.markers), ['1', '2']);
  assert.doesNotMatch(entries[0].ref, /River|New study/);
  assert.match(entries[1].ref, /River/);
  const singleHistorical = bibliography(docs, old.sources);
  assert.equal(singleHistorical[0].incomplete, true);
  const tex = latex('桥梁设计', merged, entries);
  assert.match(tex, /\\cite\{ref1\}/);
  assert.match(tex, /\\cite\{ref2\}/);
  const bib = bibtex(entries, merged);
  assert.match(bib, /版本 old/);
  assert.match(bib, /版本 new/);
  assert.match(bib, /部分结果未给出/);
  assert.match(tex, /草稿待确认/);
  assert.match(statusLabel(merged, true), /混合来源.*已编辑.*生成结论待核实/);
  const replaced = replaceSection(merged, { ...fresh, body:'## 方法\n无引文内容', sources:[] });
  assert.deepEqual(replaced.sources.map(s => s.version_id), ['new']);
  assert.deepEqual(replaced.warnings, [...old.warnings, ...fresh.warnings]);
});

test('plain markers, snippets and removed anchors are ignored; malformed or duplicate ids are refused', () => {
  const examples = '原文 [1] \\[1\\] \\[1](#evidence-1)\n~~~\n[1](#evidence-1)\n~~~\n\x60[1](#evidence-1)\x60';
  assert.deepEqual(activeCitations(examples, old.sources), { error:'', sources:[] });
  const merged = appendSection(old, { ...fresh, body:examples+'\n\n正文 [1](#evidence-1)' });
  assert.ok(merged.body.endsWith(examples+'\n\n正文 [2](#evidence-2)'));
  assert.throws(() => citedText({ body:old.body, sources:[...old.sources, ...fresh.sources] }));
  assert.throws(() => citedText({ body:old.body, sources:[{...old.sources[0], document_version_id:'conflict'}] }));
  const afterDeletion = appendSection({ ...old, body:'已移除引文' }, fresh);
  assert.deepEqual(afterDeletion.sources.map(s => s.version_id), ['new']);
  assert.throws(() => appendSection({ body:'缺失 [1](#evidence-1)',sources:[] }, fresh));
  for (const body of ['[1](#evidence-3)','[1](#evidence-1', '[9](#evidence-9)']) {
    assert.ok(activeCitations(body, old.sources).error);
    assert.throws(() => citedText({ ...old, body }));
  }
  assert.deepEqual(activeCitations('删除引用', merged.sources).sources, []);
});
