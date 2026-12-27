import test from 'node:test';
import assert from 'node:assert/strict';
import { layoutMethodRows } from '../src/components/methodLayout.ts';

function point(id, kind) {
  return {id, kind, label:id, description:id, text:id, x:0, y:0, w:100, h:40};
}
function edge(source, target, kind) {
  return {id:source+'-'+target, source, target, kind, label:kind};
}
function layout(expanded = []) {
  const points = ['A','B','C','D'].map(id => point(id, 'paper')).concat(
    point('topic','topic'), point('dataset','dataset'),
    ...['BERT','CLIP','LSTM'].map(id => point(id, 'method')));
  const links = [
    edge('A','topic','studies'), edge('B','dataset','uses'), edge('D','A','compares'),
    edge('A','BERT','uses'), edge('A','CLIP','compares'),
    edge('B','BERT','uses'), edge('B','LSTM','compares'), edge('C','BERT','compares'),
  ];
  return layoutMethodRows(points, links, 960, 460, new Set(expanded));
}
const bundle = (points, id) => points.find(p => p.bundle?.paperId === id).bundle;
const chips = (points, id) => bundle(points, id).chips.map(c => c.link.id).sort();

test('each method group aligns with its paper and keeps clear of other nodes', () => {
  const points = layout(['A','B']);
  const groups = points.filter(p => p.bundle);
  assert.deepEqual(groups.map(p => p.bundle.paperId).sort(), ['A','B','C']);
  assert.deepEqual(points.filter(p => !p.bundle).map(p => p.id).sort(), ['A','B','C','D','dataset','topic']);
  for (const group of groups) {
    assert.equal(group.y, points.find(p => p.id === group.bundle.paperId).y);
  }
  for (const [i, a] of points.entries()) for (const b of points.slice(i + 1)) {
    assert.ok(Math.abs(a.x-b.x) >= (a.w+b.w)/2 || Math.abs(a.y-b.y) >= (a.h+b.h)/2,
      a.id+' overlaps '+b.id);
  }
});

test('shared methods retain paper-specific links and roles', () => {
  const points = layout();
  assert.deepEqual(bundle(points,'A').used.map(e => e.id), ['A-BERT']);
  assert.deepEqual(bundle(points,'B').used.map(e => e.id), ['B-BERT']);
  assert.deepEqual(bundle(points,'C').baselines.map(e => e.id), ['C-BERT']);
});

test('expanding baselines is local to one paper and preserves its used methods', () => {
  const collapsed = layout();
  assert.deepEqual(chips(collapsed,'A'), ['A-BERT']);
  assert.deepEqual(bundle(collapsed,'A').baselines.map(e => e.id), ['A-CLIP']);
  const expanded = layout(['A']);
  assert.deepEqual(chips(expanded,'A'), ['A-BERT','A-CLIP']);
  assert.deepEqual(chips(expanded,'B'), ['B-BERT']);
});

test('baseline-only papers show methods immediately, paper comparisons never create groups', () => {
  const points = layout();
  assert.deepEqual(chips(points,'C'), ['C-BERT']);
  assert.ok(!points.some(p => p.bundle?.paperId === 'D'));
});

test('new names wrap inside the card, retain their identifiers, and put proposed methods first', () => {
  for (const width of [355, 570, 820, 1400]) {
    const papers = [point('untitled', 'paper')];
    const methods = Array.from({length: 24}, (_, i) => point('Deep-Feature-Alignment-Engine-'+i, 'method'));
    const links = methods.map(m => edge('untitled', m.id, 'uses'));
    links.at(-1).method_role = 'proposed';
    const row = layoutMethodRows([...papers, ...methods], links, width, 450, new Set()).find(p => p.bundle);
    assert.equal(row.bundle.chips[0].link.id, links.at(-1).id);
    assert.equal(row.bundle.chips.length, methods.length);
    for (const chip of row.bundle.chips) {
      assert.ok(chip.x >= 0 && chip.x + chip.w <= row.w);
      assert.ok(chip.y >= 0 && chip.y + 23 <= row.h);
    }
  }
});
