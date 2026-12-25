import test from 'node:test';
import assert from 'node:assert/strict';
import { appendSection, bibliography, bibtex, chapterTarget, citedText, latex, matchingSection, replaceSection, withReferences } from '../src/components/manuscript.ts';

const source = (id, n = 1) => ({
  id, filename: id + '.pdf', citation_number: n, excerpt: id, page_index: 2, version_id: 'v1',
});
const first = { body: 'A [1](#evidence-1)', sources: [source('alpha')] };
const second = { body: 'B [1](#evidence-1)', sources: [source('beta')] };

test('renumbers colliding anchors and reuses the same evidence but not a different version', () => {
  const merged = appendSection(first, second);
  assert.equal(merged.body, 'A [1](#evidence-1)\n\nB [2](#evidence-2)');
  assert.equal(merged.sources[1].id, 'beta');
  assert.equal(second.sources[0].citation_number, 1);
  assert.equal(appendSection(merged, first).sources.length, 2);
  assert.equal(appendSection(merged, { ...first, sources: [{ ...source('alpha'), version_id: 'v2' }] }).sources.length, 3);
});

test('rejects dangling anchors before save and filters deleted evidence', () => {
  for (const body of ['[2](#evidence-2)', '[2](#evidence-1)', '](#evidence-1)']) {
    assert.throws(() => citedText({ ...first, body }));
  }
  assert.throws(() => appendSection(first, { ...second, sources: [] }));
  assert.deepEqual(citedText({ ...first, body: 'Uncited' }).sources, []);
});

test('only cited papers are exported, once per work, with available metadata', () => {
  const entries = bibliography([{ id: 'alpha', metadata: { title: 'R&D', authors: ['A. Zhao','B. Ma'], year: 2026 } }],
    [...first.sources, source('alpha',2), source('deleted',3)]);
  assert.equal(entries.length, 2);
  assert.equal(entries[1].incomplete, true);
  assert.equal(entries[0].incomplete, false);
  assert.match(bibtex(entries), /A\. Zhao and B\. Ma/);
  assert.match(withReferences('text', entries), /R&D/);
  assert.match(bibtex(entries), /R\\&D/);
});

test('standalone LaTeX escapes arbitrary text, keeps table cells and cite pages', () => {
  const draft = { ...first, body: first.body + '\n## 实验\n| Name | F1 |\n| --- | --- |\n| A_B | 80% |\n\\input{tmp}' };
  const result = latex('Title', draft, bibliography([], draft.sources));
  assert.ok(result.includes('\\cite[p.~3]{ref1}'));
  assert.ok(result.includes('\\begin{tabularx}'));
  assert.ok(result.includes('A\\_B & 80\\%'));
  assert.ok(!result.includes('\\input{tmp}'));
});

test('replaces one section, respecting neighboring chapters and renumbering new sources', () => {
  const initial = { ...first, body: '## 摘要\nOld\n\n## 引言\n' + first.body + '\n\n## 方法\nPlan' };
  const next = { ...second, body: '## 引言\n' + second.body };
  const merged = replaceSection(initial, next);
  assert.equal(merged.body, '## 摘要\nOld\n\n## 引言\nB [2](#evidence-2)\n\n## 方法\nPlan');
  assert.equal(merged.sources.length, 1);
  assert.equal(merged.sources[0].id, 'beta');
  assert.equal(matchingSection({ ...initial, body: initial.body + '\n## 引言' }, next), undefined);
});

test('fills a generated outline one chapter at a time and protects manual changes', () => {
  const outline = '## 摘要\n\n计划甲\n\n## 引言\n\n计划乙\n\n## 相关工作\n\n计划丙\n\n## 方法\n\n方法设计';
  const initial = { body: outline, outline, sources: [] };
  const abstract = replaceSection(initial, { ...first, body: '## 摘要\n\n' + first.body });
  assert.equal(chapterTarget({ ...abstract, outline }, '摘要').untouched, false);
  assert.equal(chapterTarget({ ...abstract, outline }, '引言').untouched, true);
  const intro = replaceSection(abstract, { ...second, body: '## Introduction\n\n' + second.body });
  assert.equal(chapterTarget({ ...intro, outline }, '相关工作').untouched, true);
  const edited = intro.body.replace('计划丙','手写段落');
  assert.equal(chapterTarget({ body: edited, outline }, '相关工作').untouched, false);
  assert.equal(chapterTarget({ body: outline }, '引言').untouched, false);
  const final = replaceSection(intro, { ...first, body: '## Related Work\n\n' + first.body });
  assert.equal(final.body, outline.replace('计划甲',first.body).replace('计划乙','B [2](#evidence-2)').replace('计划丙',first.body));
  assert.deepEqual(final.sources.map(s => s.id), ['alpha','beta']);
  assert.equal(initial.body, outline);
});

test('keeps numbered headings, original spacing and nested sections, ignoring headings in code', () => {
  const body = '# 论文\r\n~~~md\r\n## 引言\r\n~~~\r\n\r\n## 第一章 绪论\r\n\r\n待补充。\r\n\r\n### 1.1 动机\r\n保留\r\n## 结论\r\n末尾';
  const next = { body: '## 引言\n\n第一段\n\n第二段', sources: [] };
  assert.equal(chapterTarget({body},'Introduction').untouched, true);
  assert.equal(replaceSection({body,sources:[]},next).body, body.replace('待补充。','第一段\r\n\r\n第二段'));
  assert.equal(chapterTarget({body:body+'\n## 1. Introduction'},'引言'), undefined);
  assert.equal(chapterTarget({body:'## 2.1 Related Work\n\n'},'相关工作').untouched, true);
});

test('empty slots keep the next heading separate and invalid replacements are refused', () => {
  const draft = {body: '## Abstract\n## 1 Introduction\ntext', sources: []};
  const part = {body: '## 摘要\n\n内容', sources: []};
  assert.equal(replaceSection(draft, part).body, '## Abstract\n\n内容\n\n## 1 Introduction\ntext');
  for (const body of ['## 摘要\n', '## 摘要\n\n内容\n## 引言\n更多', '## 相关工作\n没有对应章节']) {
    assert.throws(()=>replaceSection(draft, {body,sources:[]}));
  }
  assert.throws(()=>replaceSection(draft, {body:'## 摘要\n[5](#evidence-5)',sources:[]}));
});

test('all four final chapters fill in either language without replacing adjacent text or losing citations', () => {
  const chapters = [
    ['研究方法','Methods'], ['实验设计','Experimental Design'],
    ['结果与讨论','Results and Discussion'], ['结论与展望','Conclusion'],
  ];
  for (const language of [0,1]) {
    const outline = '## 摘要\n\n保留\n\n' + chapters.map((titles,i)=>'## '+titles[language]+'\n\n计划'+i).join('\n\n');
    let draft = {body:outline, sources:[]};
    let expected = outline;
    for (const i of [2,0,3,1]) {
      const titles = chapters[i];
      assert.equal(chapterTarget({...draft,outline},titles[0]).untouched,true);
      const section = {body:'## '+titles[1-language]+'\n\n**正文** '+i+' [1](#evidence-1)',sources:[source('doc'+i)]};
      draft = replaceSection(draft,section);
      const n = draft.sources.length;
      expected = expected.replace('计划'+i,'**正文** '+i+' ['+n+'](#evidence-'+n+')');
      assert.equal(draft.body,expected);
      assert.equal(chapterTarget({...draft,outline},titles[0]).untouched,false);
      assert.equal(draft.sources.at(-1).id,'doc'+i);
      assert.equal(matchingSection({...draft,body:draft.body+'\n\n## '+titles[1-language]},section),undefined);
    }
  }
});
