import assert from 'node:assert/strict';
import test from 'node:test';
import { cardLabels, filteredResults, isClue, relationLabel } from '../src/components/paperRelationsModel.ts';

const reason = (seed_id,kind) => ({seed_id,kind,label:kind});
const mixed = {id:'x',relations:[reason('a','baseline'),reason('a','reference'),reason('b','shared'),
  reason('c','topic'),reason('b','benchmark'),reason('b','cited')]};
const clue = {id:'y',relations:[reason('a','topic'),reason('a','benchmark'),reason('b','semantic')]};
const papers = [mixed,clue];

test('only references, inverse citations, and shared references produce wires', () => {
  for (const kind of ['baseline','topic','semantic','related','common','benchmark','author','unknown'])
    assert.ok(isClue(kind));
  const graph = filteredResults(papers,['a','b','c'],'all');
  assert.equal(graph.length,1);
  assert.deepEqual(graph[0].relations.map(r=>r.kind),['reference','shared','cited']);
  assert.deepEqual(graph[0].supplementary.map(r=>r.kind),['baseline','topic','benchmark']);
  assert.deepEqual(filteredResults(papers,['a','b','c'],'clues').map(p=>p.id),['y']);
});

test('categories label each citation direction independently and never count clue-only seeds', () => {
  const [paper] = filteredResults(papers,['a','b','c'],'all');
  assert.deepEqual(cardLabels([...paper.relations,reason('a','reference')]),
    ['被 1 篇种子引用','引用 1 篇种子','与 1 篇种子有共同参考文献']);
  assert.equal(relationLabel(reason('a','cited')),'候选论文引用了种子');
  assert.equal(relationLabel(reason('a','reference')),'种子引用了候选论文');
  for (const kind of ['reference','shared','cited']) {
    const [one] = filteredResults(papers,['a','b','c'],kind);
    assert.deepEqual(one.relations.map(r=>r.kind),[kind]);
  }
});

test('direction changes reclassify a mixed candidate and preserve the original response', () => {
  const before = JSON.stringify(papers);
  assert.deepEqual(filteredResults(papers,['c'],'all'),[]);
  const [only] = filteredResults(papers,['c'],'clues');
  assert.equal(only.id,'x');
  assert.deepEqual(only.relations,[reason('c','topic')]);
  assert.deepEqual(filteredResults(papers,['a'],'cited'),[]);
  assert.deepEqual(filteredResults(papers,[],'clues'),[]);
  assert.equal(JSON.stringify(papers),before);
});

test('a candidate with no citation has only distinct clue labels', () => {
  const [result] = filteredResults([clue], ['a','b'],'clues');
  assert.deepEqual(cardLabels([...result.relations,reason('b','topic')]),['topic','benchmark','semantic']);
  assert.deepEqual(result.supplementary,[]);
});
