import assert from 'node:assert/strict';
import test from 'node:test';
import { getCitedSources, remarkCitationLinks } from '../src/citationLinks.ts';

const text = value => ({ type: 'text', value });
test('preview and inline links select the same local sources while preserving legacy lists', () => {
  const sources = [{ citation_number: 1 }, { citation_number: 2 }, { id: 'attachment' }];
  const body = '[1](#evidence-1) [2](https://example.org/#evidence-2) [1](#evidence-2) `[2](#evidence-2)`';
  assert.deepEqual(getCitedSources(sources, body), [sources[0], sources[2]]);
  assert.deepEqual(getCitedSources(sources, '旧回答 [2]'), sources);
});

const link = n => ({ type: 'link', url: '#evidence-' + n, children: [text(String(n))] });
function render(children, draft = false) {
  const tree = { type: 'root', children: [{ type: 'paragraph', children }] };
  remarkCitationLinks(new Set([1, 2]), { draft })(tree);
  return tree.children[0].children;
}

test('paper references are left intact when the reader already emitted a link', () => {
  assert.deepEqual(render([text('研究[1]和【1】。'), link(1)]), [text('研究[1]和【1】。'), link(1)]);
  assert.equal(render([text('[2]')])[0].url, '#evidence-2');
});

test('adjacent badges keep separate targets and later repeated citations', () => {
  assert.deepEqual(render([link(1), text(' '), link(1), text(' '), link(2), text('。另一项'), link(1)]),
    [link(1), link(2), text('。另一项'), link(1)]);
});

test('only chat opts into plain markers and suppresses unverified draft IDs', () => {
  const paper = text('原文[1]、[ID:2]');
  const tree = { type: 'root', children: [{ type: 'paragraph', children: [paper] }] };
  remarkCitationLinks(new Set([1, 2]))(tree);
  assert.deepEqual(tree.children[0].children, [paper]);
  assert.deepEqual(render([paper]), [text('原文'), link(1), text('、'), link(2)]);
  assert.deepEqual(render([text('依据[3][ID:3]')], true), [text('依据')]);
  assert.deepEqual(render([text('依据[3][ID:3]')]), [text('依据[3]')]);
});

test('chat rejects mismatched anchors and preserves external links and code', () => {
  const mismatch = { ...link(1), children: [text('2')] };
  const external = { ...link(1), url: 'https://example.org/#evidence-1' };
  const code = { type: 'inlineCode', value: '[ID:1]' };
  assert.deepEqual(render([mismatch, external, code]), [text('[引用编号不匹配]'), external, code]);
});
