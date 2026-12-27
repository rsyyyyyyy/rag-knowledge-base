import assert from 'node:assert/strict';
import test from 'node:test';
import { remarkCitationLinks } from '../src/citationLinks.ts';

const text = value => ({ type: 'text', value });
const link = n => ({ type: 'link', url: '#evidence-' + n, children: [text(String(n))] });
function render(children) {
  const tree = { type: 'root', children: [{ type: 'paragraph', children }] };
  remarkCitationLinks(new Set([1, 2]))(tree);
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
