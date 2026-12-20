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
