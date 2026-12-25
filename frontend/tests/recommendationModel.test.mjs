import test from 'node:test';
import assert from 'node:assert/strict';
import {buildLists, restoreFeedback, mark, primaryReason, why} from '../src/components/recommendationModel.ts';

const result = {
  papers:['seed','root','peer','extra'].map(id=>({id,title:id})),
  recommendations:[
    {id:'root',signals:[{kind:'interest'},{kind:'foundation',label:'DOI', origin:'seed'}]},
    {id:'peer',signals:[{kind:'dataset',label:'Example 2.0',origin:'seed'}]},
    {id:'extra',signals:[{kind:'term',label:'Example 2.0',origin:'seed'}]},
  ],
};
const ids=rows=>rows.map(r=>r.paper.id);
test('goals use exact evidence types and separate interests from history',()=>{
  const {lists}=buildLists(result,restoreFeedback(null),'topic','seed');
  assert.deepEqual(ids(lists.focus),['root']);
  assert.deepEqual(ids(lists.dataset),[]);
  const unfiltered=buildLists(result,restoreFeedback(null),'','seed');
  assert.deepEqual(ids(unfiltered.lists.dataset),['peer']);
  assert.deepEqual(ids(lists.all),['root','peer','extra']);
  assert.deepEqual(ids(lists.foundation),['root']);
  const reason=primaryReason(lists.foundation[0].item,'foundation');
  assert.match(why(reason,'起点'),/起点 的参考文献/);
  assert.match(why({...reason,kind:'followup'},'起点'),/本篇引用了 起点/);
  assert.match(why(result.recommendations[2].signals[0],'起点'),/尚未确认/);
});
test('hidden items disappear from all reading goals and can be restored',()=>{
  let f=restoreFeedback('broken');
  f=mark(f,'saved','root');
  assert.deepEqual(f.saved,['root']);
  f=mark(f,'hidden','root');
  assert.deepEqual(f.saved,[]);
  const {lists}=buildLists(result,restoreFeedback(JSON.stringify(f)),'topic','seed');
  assert.equal(lists.focus.length,0);
  assert.equal(lists.foundation.length,0);
  assert.deepEqual(ids(lists.hidden),['root']);
  assert.deepEqual(mark(f,'hidden','root'),{saved:[],hidden:[]});
});
test('queue is independent from the current seed, topic or limited recommendation subset',()=>{
  const f=restoreFeedback(JSON.stringify({saved:['missing','seed','other','other',false]}));
  const {lists}=buildLists(result,f,'topic','seed',[{id:'other',metadata:{filename:'other.pdf'}}]);
  assert.deepEqual(ids(lists.saved),['seed','other']);
  assert.equal(lists.saved[1].paper.title,'other.pdf');
});
