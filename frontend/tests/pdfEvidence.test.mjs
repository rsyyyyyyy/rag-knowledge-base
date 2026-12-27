import assert from 'node:assert/strict';
import test from 'node:test';
import { pdfEvidence } from '../src/components/pdfEvidence.ts';

const sources = [
  { citation_number: 1, page_index: 3, rects: [[.1, .35, .8, .6]], preview_outline: true, object_label: '图 2' },
  { citation_number: 2, page_index: 3, rects: [[.1, .7, .8, .72], [.1, .73, .5, .75]] },
  { citation_number: 3, page_index: 4, rects: [[.1, .12, .8, .14]], preview_outline: true, object_label: '公式 2' },
];

test('the active text citation does not borrow any figure or other page rectangles', () => {
  const { target, evidence } = pdfEvidence(sources, 52, 5, 2);
  assert.equal(evidence.length, 3);
  assert.deepEqual(target.rects, sources[1].rects);
  assert.equal(target.outline, false);
  assert.equal(target.pageIndex, 3);
});

test('toolbar selection overrides focus until the next answer citation click', () => {
  const selected = { selectionId: 9, index: 2 };
  const { target } = pdfEvidence(sources, 52, 9, 2, selected);
  assert.equal(target.number, 3);
  assert.equal(target.outline, true);
  assert.deepEqual(target.rects, sources[2].rects);
  assert.equal(pdfEvidence(sources, 52, 10, 2, selected).target.number, 2);
});

test('file-level entry opens the first position, without switching to unrelated evidence on a missing focus', () => {
  const reversed = [...sources].reverse();
  assert.equal(pdfEvidence(reversed, 52).target.number, 1);
  assert.equal(pdfEvidence(sources, 0).target, undefined);
  assert.equal(pdfEvidence(sources, 4, 1, 3).target, undefined);
  assert.equal(pdfEvidence([{ page_index: 0, citation_number: 1 }], 1, 1, 1).target.rects.length, 0);
});
