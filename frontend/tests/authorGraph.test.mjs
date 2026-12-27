import test from 'node:test';
import assert from 'node:assert/strict';
import {prepare, sliceGraph} from '../src/components/graphModel.ts';

const defaults = {view:'network', kinds:['paper','author'], year:'', selectedIds:null,
  relation:'', focus:'', highlight:[], showMentions:false};

function fixture(legacy = false) {
  const papers = [
    {id:'p1', title:'One', filename:'one.pdf', year:2024, authors:['Li Lin','Han Yu','Bo Wu']},
    {id:'p2', title:'Two', filename:'two.pdf', year:2025, authors:['Mei Sun','Li Lin','Kai Chen']},
  ];
  const entities = [...new Set(papers.flatMap(p => p.authors))].map(label =>
    ({id:label, kind:'author', label, description:label}));
  const roles = [[['first','corresponding'], ['co_first'], []], [['first'], [], ['corresponding']]];
  // Link order is independent of byline order, including on older servers.
  const links = papers.flatMap((p,i) => p.authors.map((target,j) => ({
    id:p.id+'-'+j, source:p.id, target, kind:'authored', label:'署名作者',
    ...(legacy ? {} : {author_roles:roles[i][j]}),
  }))).reverse();
  return prepare({papers, entities, links, edges:[]});
}

const edgeIds = graph => graph.links.map(e => e.id).sort();

test('author roles apply per paper and dual roles produce only one edge', () => {
  const graph = sliceGraph(fixture(), defaults);
  assert.equal(graph.counts.author, 4);
  assert.equal(graph.links.find(e => e.id === 'p1-0').label, '第一作者 / 通讯作者');
  assert.equal(graph.links.find(e => e.id === 'p1-1').label, '共同第一作者');
  assert.equal(graph.links.find(e => e.id === 'p2-2').label, '通讯作者');
  assert.equal(graph.authorIds.has('Bo Wu'), false);
  assert.deepEqual(edgeIds(graph), ['p1-0','p1-1','p2-0','p2-2']);
  assert.ok(!graph.nodes.some(n => n.id === 'Bo Wu'));
});

test('all authors includes ordinary bylines without changing subsequent default views', () => {
  const model = fixture();
  const all = sliceGraph(model, {...defaults, showAllAuthors:true});
  assert.equal(all.counts.author, 5);
  assert.equal(all.authorIds.has('Bo Wu'), true);
  assert.deepEqual(edgeIds(all), ['p1-0','p1-1','p1-2','p2-0','p2-1','p2-2']);
  assert.deepEqual(edgeIds(sliceGraph(model, defaults)), ['p1-0','p1-1','p2-0','p2-2']);
});

test('year and paper scope cannot promote an ordinary role from a different paper', () => {
  const model = fixture();
  for (const scope of [{year:'2025'}, {selectedIds:['p2']}]) {
    const graph = sliceGraph(model, {...defaults, ...scope});
    assert.equal(graph.counts.author, 2);
    assert.deepEqual(edgeIds(graph), ['p2-0','p2-2']);
    assert.ok(!graph.nodes.some(n => n.id === 'Li Lin'));
    assert.deepEqual(edgeIds(sliceGraph(model, {...defaults, ...scope, showAllAuthors:true})),
      ['p2-0','p2-1','p2-2']);
  }
});

test('legacy bylines use the first listed name and never infer correspondence from last place', () => {
  const graph = sliceGraph(fixture(true), defaults);
  assert.equal(graph.counts.author, 2);
  assert.deepEqual(edgeIds(graph), ['p1-0','p2-0']);
});

test('highlighting ordinary authors respects the active author filter', () => {
  const model = fixture();
  const options = {...defaults, highlight:['p1','p1-2','Bo Wu']};
  const graph = sliceGraph(model, options);
  assert.deepEqual(graph.nodes.map(n => n.id), ['p1']);
  assert.deepEqual(edgeIds(sliceGraph(model, {...options, showAllAuthors:true})), ['p1-2']);
});
