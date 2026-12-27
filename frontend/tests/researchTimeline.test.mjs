import test from 'node:test';
import assert from 'node:assert/strict';
import {prepare} from '../src/components/graphModel.ts';
import {buildTimeline} from '../src/components/researchTimeline.ts';

const entities = [
  {id:'intent', kind:'topic', label:'多模态意图识别'},
  {id:'memory', kind:'topic', label:'工作记忆建模'},
  {id:'speech', kind:'topic', label:'语音识别'},
  {id:'v1', kind:'dataset', label:'MIntRec'},
  {id:'v2', kind:'dataset', label:'MIntRec 2.0'},
  {id:'ood', kind:'dataset', label:'MIntRec 2.0-OOD'},
];
const ids = papers => papers.map(p => p.id);
function fixture(years, rows) {
  const papers = Object.entries(years).map(([id, year]) =>
    ({id, title:id, filename:id+'.pdf', year, version_id:'current'}));
  const links = rows.map(([source, target, kind, overrides], i) => ({
    id:'edge'+i, source, target, kind, label:kind,
    proof:overrides === null ? undefined : {
      id:source, excerpt:source+' '+target, document_version_id:'current', ...overrides,
    },
  }));
  return prepare({papers, entities, links, edges:[]});
}

function seed() {
  return fixture({AML:null, CDPR:2026, LGHN:2026, ProMemAssist:2025}, [
    ['AML','intent','studies'], ['CDPR','intent','studies'], ['LGHN','intent','studies'],
    ['ProMemAssist','memory','studies'], ['CDPR','speech','mentions'],
    ['AML','v2','uses'], ['CDPR','v2','uses'], ['LGHN','v2','uses'], ['AML','v2','uses'],
    ['CDPR','v1','uses'], ['LGHN','v1','uses'], ['AML','v1','mentions'], ['AML','ood','uses'],
  ]);
}

test('topics keep same-year papers together and ignore incidental mentions', () => {
  const model = seed();
  const {groups, ungrouped} = buildTimeline(model, new Set(model.papers.keys()), 'topic');
  assert.deepEqual(groups.map(g => g.label), ['多模态意图识别', '工作记忆建模']);
  assert.deepEqual(ids(groups[0].papers).sort(), ['AML','CDPR','LGHN']);
  assert.deepEqual(groups[0].years.map(y => [y.year, ids(y.papers)]), [[2026,['CDPR','LGHN']], [null,['AML']]]);
  assert.deepEqual(ids(groups[1].papers), ['ProMemAssist']);
  assert.deepEqual(ungrouped, []);
});

test('benchmarks keep versions separate, deduplicate use and allow multiple memberships', () => {
  const model = seed();
  const {groups, ungrouped} = buildTimeline(model, new Set(model.papers.keys()), 'dataset');
  assert.deepEqual(groups.map(g => [g.id, ids(g.papers).sort()]), [
    ['v2', ['AML','CDPR','LGHN']], ['v1', ['CDPR','LGHN']], ['ood', ['AML']],
  ]);
  assert.deepEqual(ids(ungrouped), ['ProMemAssist']);
  assert.equal(groups[0].proofs.get('AML').excerpt, 'AML v2');
});

test('each timeline runs from earliest to latest with undated papers last', () => {
  const years = {unknown:null, recent:2025, early:2018, middle:2021};
  const model = fixture(years, Object.keys(years).map(id => [id, 'intent', 'studies']));
  const {groups} = buildTimeline(model, new Set(model.papers.keys()), 'topic');
  assert.deepEqual(ids(groups[0].papers), ['early','middle','recent','unknown']);
});

test('evaluation timelines exclude unrelated roles and separate tasks on one dataset', () => {
  const rows = [
    ['alpha', 'v1', 'uses'], ['beta', 'v1', 'uses'], ['gamma', 'v1', 'uses'],
    ['delta', 'v1', 'uses'], ['epsilon', 'v1', 'pretrains'], ['zeta', 'v1', 'uses'],
    ['alpha', 'intent', 'studies'], ['beta', 'memory', 'studies'],
  ];
  const model = fixture({alpha:2020, beta:2021, gamma:2022, delta:2023, epsilon:2024, zeta:2025}, rows);
  for (const [i, role] of ['evaluation','evaluation','training','validation','pretraining','unspecified'].entries()) {
    model.links[i].dataset_role = role;
  }
  const {groups, ungrouped} = buildTimeline(model, new Set(model.papers.keys()), 'dataset');
  assert.deepEqual(groups.map(g => ids(g.papers)).sort(), [['alpha'], ['beta']]);
  assert.deepEqual(ids(ungrouped).sort(), ['delta','epsilon','gamma','zeta']);
});

test('paper filters remove out-of-scope groups and ungrouped papers', () => {
  const model = seed();
  const {groups, ungrouped} = buildTimeline(model, new Set(['CDPR']), 'dataset');
  assert.deepEqual(groups.map(g => g.id).sort(), ['v1','v2']);
  for (const group of groups) assert.deepEqual(ids(group.papers), ['CDPR']);
  assert.deepEqual(ungrouped, []);
  const empty = buildTimeline(model, new Set(), 'topic');
  assert.deepEqual(empty.groups, []);
  assert.deepEqual(empty.ungrouped, []);
});

test('wrong roles, missing evidence and mismatched papers or versions stay ungrouped', () => {
  const model = fixture({A:2020, B:2023}, [
    ['A','intent','uses'], ['A','v1','studies'], ['A','v2','compares'],
    ['A','intent','studies',null], ['A','v1','uses',{excerpt:'   '}],
    ['B','intent','studies',{id:'A'}],
    ['B','v2','uses',{version_id:'old', document_version_id:'old'}],
    ['B','intent','studies',{version_id:'current', document_version_id:'old'}],
  ]);
  for (const mode of ['topic','dataset']) {
    const result = buildTimeline(model, new Set(model.papers.keys()), mode);
    assert.deepEqual(result.groups, []);
    assert.deepEqual(ids(result.ungrouped).sort(), ['A','B']);
  }
});
