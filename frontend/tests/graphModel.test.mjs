import test from 'node:test';
import assert from 'node:assert/strict';
import {answerLines, prepare, sliceGraph, matches} from '../src/components/graphModel.ts';

function fixture(count = 4) {
  const papers = Array.from({length:count}, (_, i) => ({
    id: 'p' + i, filename: 'p' + i + '.pdf', title: 'Paper ' + i, year: 2020 + i,
  }));
  const entities = [{id:'dataset',kind:'dataset',label:'MIntRec 2.0',description:'数据集'}];
  const links = papers.slice(0,3).map((p, i) => ({
    source:p.id, target:'dataset', kind:i===2?'mentions':'uses', id:'e'+i, proof:{id:p.id},
  }));
  return prepare({papers,entities,links,edges:[]});
}
const defaults = {view:'network',kinds:['paper','dataset'],year:'',selectedIds:null,relation:'',focus:'',highlight:[],showMentions:false};

test('grouped local answers keep paper citations and separate use, baselines and mentions', () => {
  const answer = ['CDPR · 使用 · BERT [1]', 'AML · 对比基线 · BERT [2]', 'LGHN · 使用 · BERT [3]',
    'CSV · 提及 · BERT [4]', '请核对原文。'].join('\n');
  assert.deepEqual(answerLines({answer,mode:'local'}), [
    'CDPR [1]、LGHN [3] 均使用了 BERT。', 'AML [2] 将 BERT 作为对比基线。', 'CSV [4] 提及了 BERT。', '请核对原文。',
  ]);
  assert.deepEqual(answerLines({answer,mode:'ai'}), answer.split('\n'));
});

test('keeps isolated papers and distinguishes use from mention',()=>{
  const model = fixture();
  assert.equal(sliceGraph(model, defaults).nodes.length,5);
  assert.equal(sliceGraph(model, defaults).links.length,2);
  assert.equal(sliceGraph(model, {...defaults, showMentions:true}).links.length,3);
  assert.equal(model.pairs.length,1);
  assert.deepEqual(model.pairs[0].examples.map(e=>e.id),['p0','p1']);
  assert.equal(matches(model,model.index.get('dataset'),'mintrec2.0'),true);
});

function questionMap() {
  const papers = [...fixture().papers.values()];
  const entities = [
    {id:'topic',kind:'topic',label:'多模态意图识别'},
    {id:'aside',kind:'topic',label:'语音识别'},
    {id:'issue',kind:'problem',label:'模态不一致'},
    {id:'asideIssue',kind:'problem',label:'类别不平衡'},
  ];
  const links = [
    ['p1','aside','mentions'], ['p2','asideIssue','mentions'], ['p0','issue','mentions'],
    ['p0','topic','studies'], ['p1','topic','studies'], ['p1','issue','addresses'],
    ['p2','topic','mentions'],
  ].map(([source,target,kind],i) => ({source,target,kind,id:'l'+i,proof:{id:source}}));
  return prepare({papers,entities,links,edges:[]});
}

function compareLayers(model, overrides = {}) {
  const opts = {...defaults,kinds:['paper','topic','problem'],...overrides};
  const base = sliceGraph(model,opts);
  const shown = sliceGraph(model,{...opts,showMentions:true});
  assert.deepEqual(shown.nodes,base.nodes);
  assert.deepEqual(shown.filters,base.filters);
  assert.ok(!shown.filters.includes('mentions'));
  assert.deepEqual(shown.counts,base.counts);
  assert.deepEqual(shown.links.filter(e=>e.kind!=='mentions'),base.links);
  const extras = shown.links.filter(e=>e.kind==='mentions');
  assert.equal(extras.length,base.mentionCount);
  const ids = new Set(shown.nodes.map(n=>n.id));
  for (const e of shown.links) assert.ok(ids.has(e.source) && ids.has(e.target));
  for (const n of shown.nodes) {
    if (n.kind !== 'paper') assert.ok(base.links.some(e=>e.target===n.id));
  }
  return {base, extras:extras.map(e=>e.id)};
}

test('mention overlays never introduce a topic, a question or a new formal relation',()=>{
  const model=questionMap();
  const {base,extras}=compareLayers(model);
  assert.deepEqual(extras,['l2','l6']);
  assert.equal(base.counts.topic,1);
  assert.equal(base.counts.problem,1);
  assert.deepEqual([...model.coreIds].sort(),['issue','p0','p1','p2','p3','topic']);
  assert.deepEqual(compareLayers(model,{kinds:['paper','topic']}).extras,['l6']);
  assert.deepEqual(compareLayers(model,{relation:'studies'}).extras,[]);
  assert.deepEqual(compareLayers(model,{relation:'mentions'}).base.nodes,base.nodes);
});

test('selected papers, year, focus and answer restrict both endpoints of a mention',()=>{
  const model=questionMap();
  const {base}=compareLayers(model,{selectedIds:['p0','p2']});
  assert.equal(base.counts.problem,0);
  assert.equal(base.counts.paper,2);
  assert.deepEqual(compareLayers(model,{year:'2022'}).base.nodes.map(n=>n.id),['p2']);
  assert.deepEqual(compareLayers(model,{focus:'p0'}).extras,[]);
  assert.deepEqual(compareLayers(model,{focus:'p1'}).extras,['l2']);
  assert.deepEqual(compareLayers(model,{focus:'asideIssue'}).base.nodes,[]);
  assert.deepEqual(compareLayers(model,{highlight:['p1','p2','l0','aside','l1','asideIssue']}).base.nodes.map(n=>n.id),['p1','p2']);
  assert.deepEqual(compareLayers(model,{highlight:['p0','p1','issue','l2','l5']}).extras,['l2']);
});

test('truncation never promotes a mention or leaves a detached concept',()=>{
  const papers = [...fixture(40).papers.values()];
  const entities = papers.map((p,i)=>({id:'t'+i,kind:'topic',label:'Topic '+i}));
  const links = papers.flatMap((p,i)=>[
    {source:p.id,target:'t'+((i+1)%40),kind:'mentions',id:'m'+i},
    {source:p.id,target:'t'+i,kind:'studies',id:'s'+i},
  ]);
  const {base,extras}=compareLayers(prepare({papers,entities,links,edges:[]}));
  assert.equal(base.nodes.length,65);
  assert.ok(base.limited);
  assert.ok(extras.length);
  const manyLinks = papers.slice(0,12).flatMap(p => entities.slice(0,12).map(t =>
    ({source:p.id,target:t.id,kind:'studies',id:p.id+t.id})));
  manyLinks.push({source:'p0',target:'t39',kind:'studies',id:'last'});
  const capped = compareLayers(prepare({papers,entities,links:manyLinks,edges:[]})).base;
  assert.equal(capped.links.length,110);
  assert.ok(capped.limited);
  assert.ok(!capped.nodes.some(n=>n.id==='t39'));
});

test('filters limit endpoints and highlights retain only related facts',()=>{
  const model = fixture();
  assert.equal(sliceGraph(model,{...defaults,year:'2023'}).links.length,0);
  assert.equal(sliceGraph(model,{...defaults,view:'papers',selectedIds:['p0','p2']}).links.length,0);
  const answer = sliceGraph(model,{...defaults,highlight:['e1','p1','dataset']});
  assert.deepEqual(answer.links.map(e=>e.id),['e1']);
  assert.equal(answer.nodes.length,2);
  const focus = sliceGraph(model,{...defaults,focus:'p0'});
  assert.deepEqual(focus.nodes.map(n=>n.id).sort(),['dataset','p0','p1']);
});

test('large networks keep connected endpoints and support focus outside the first 65',()=>{
  const model=fixture(100);
  const view=sliceGraph(model,defaults);
  assert.equal(view.nodes.length,65);
  assert.ok(view.limited);
  assert.equal(view.links.length,2);
  assert.deepEqual(sliceGraph(model,{...defaults,focus:'p99'}).nodes.map(n=>n.id),['p99']);
});

test('paper view bundles a pair without mixing in similarity clues or losing citation direction', () => {
  const {papers, links, nodes} = fixture();
  const model = prepare({papers:[...papers.values()], entities:nodes.filter(n=>n.kind!=='paper'), links, edges:[
    {id:'similar', from:'p0', to:'p2', kind:'semantic', details:[]},
    {id:'keywords', from:'p1', to:'p0', kind:'topic', details:[]},
    {id:'overlap', from:'p0', to:'p1', kind:'shared', details:[]},
    {id:'cites', from:'p1', to:'p0', kind:'citation', details:[]},
  ]});
  const opts = {...defaults, view:'papers'};
  const overview = sliceGraph(model, opts);
  assert.equal(overview.nodes.length,4);
  assert.equal(overview.links.length,1);
  assert.equal(overview.links[0].label,'引用 +2');
  assert.equal(overview.links[0].source,'p1');
  assert.equal(overview.links[0].directed,true);
  assert.equal(model.linkIndex.get('cites').label,'引用');
  assert.deepEqual(sliceGraph(model,{...opts,relation:'semantic'}).links.map(e=>e.id),['similar']);
  assert.equal(sliceGraph(model,{...opts,relation:'common'}).links[0].label,'共用数据集');
  assert.equal(sliceGraph(model,{...opts,focus:'p2'}).links.length,0);
});
