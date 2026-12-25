import assert from 'node:assert/strict';
import test from 'node:test';
import { groupCitations, mapScope, mapGeometry } from '../src/components/citationMap.ts';

const papers = [...'abcdef'].map(id => ({id,version_id:'v1'}));
const ids = papers.map(p=>p.id);
const proof = id => ({id,document_version_id:'v1',excerpt:'Reference text'});
const cites = (source,target) => ({source,target,kind:'citation',evidence:[{proof:proof(source)}]});
const both = (source,target,n=1) => ({source,target,kind:'coupling',
  evidence:Array.from({length:n},(_,i)=>({title:'title '+i,proof:proof(source),other_proof:proof(target)}))});
const witness = id => ({source:'a',target:'b',kind:'cocited',
  evidence:[{witness_id:id,proof:proof(id),other_proof:proof(id)}]});

test('three papers share references while the fourth has only a similarity hint',()=>{
  const data={papers,links:[both('a','b',2),both('a','c',5),both('c','b',3),
    {...both('d','a'),kind:'semantic'}, {...both('d','a'),kind:'common'}]};
  const grouped=groupCitations(data);
  assert.deepEqual(grouped.coupling.map(p=>p.evidence.length),[5,3,2]);
  assert.deepEqual(grouped.citation,[]);
  const scope=mapScope(grouped.coupling,['a','b','c','d']);
  assert.deepEqual(scope.isolated,['d']);
  const layout=mapGeometry(scope,560);
  assert.equal(layout.centers.size,3);
  assert.equal(layout.paths.length,3);
  for(const edge of layout.paths) assert.ok(!edge.d.includes('NaN'));
});

test('a reference must match the current edition and both local PDFs must supply evidence',()=>{
  const stale=both('a','b');
  stale.evidence[0].other_proof.document_version_id='old';
  const partial=both('b','c');
  delete partial.evidence[0].proof;
  const rows=groupCitations({papers,links:[stale,partial,cites('a','x'),cites('b','b'),witness('a'),witness('q')]});
  assert.deepEqual(rows,{citation:[],coupling:[],cocited:[]});
});

test('a pair with several types stays separate, reciprocal arrows count one pair',()=>{
  const links=[cites('b','a'),cites('b','a'),cites('a','b'),cites('a','b'),
    both('a','b',4),both('b','a',4),witness('c'),witness('c')];
  const grouped=groupCitations({papers,links});
  assert.equal(grouped.citation.length,1);
  assert.equal(grouped.citation[0].reciprocal,true);
  assert.equal(grouped.citation[0].evidence.length,2);
  for (const kind of ['coupling','cocited']) {
    const {paths}=mapGeometry(mapScope(grouped[kind],ids),520);
    assert.equal(paths.length,1);
    assert.equal(paths[0].pair.reciprocal,false);
  }
  assert.equal(grouped.coupling[0].evidence.length,4);
  assert.equal(grouped.cocited[0].evidence.length,1);
  assert.equal(grouped.cocited[0].evidence[0].witness_id,'c');
});

test('six papers show all eleven citations once, with separate ports and correct directions',()=>{
  const expected='cd ce cb ad ae ab be fe fc fd fb'.split(' ').sort();
  const links=expected.map(([a,b])=>cites(a,b));
  const scope=mapScope(groupCitations({papers,links}).citation,ids);
  assert.equal(scope.groups.length,1);
  assert.deepEqual([...scope.nodes].sort(),ids);
  assert.equal(scope.visible.length,11);
  const distance=(p,q)=>Math.hypot(p.x-q.x,p.y-q.y);
  for (const width of [360,560,1040]) {
    const {centers,paths}=mapGeometry(scope,width);
    assert.equal(centers.size,6);
    assert.deepEqual(paths.map(({pair})=>pair.source+pair.target).sort(),expected);
    const ports=new Set();
    for (const {pair,d,start,end} of paths) {
      assert.doesNotMatch(d,/NaN|Infinity|undefined/);
      const a=centers.get(pair.source), b=centers.get(pair.target);
      assert.ok(distance(start,a)<distance(start,b));
      assert.ok(distance(end,b)<distance(end,a));
      for (const p of [start,end]) ports.add(p.x+','+p.y);
    }
    assert.equal(ports.size,22);
  }
});

test('components follow connections in either direction and do not invent links to isolated papers',()=>{
  const links=[cites('b','a'),cites('b','c'),cites('d','e')];
  const scope=mapScope(groupCitations({papers,links}).citation,ids);
  assert.deepEqual(scope.groups.map(g=>[...g.nodes].sort().join('')).sort(),['abc','de']);
  assert.deepEqual(scope.isolated,['f']);
  const {centers,paths}=mapGeometry(scope,820);
  assert.deepEqual([...centers.keys()].sort(),[...'abcde']);
  assert.deepEqual(paths.map(({pair})=>pair.source+pair.target).sort(),['ba','bc','de']);
  const empty=mapScope([],ids);
  assert.deepEqual(empty.groups,[]);
  assert.deepEqual(empty.isolated,ids);
});

test('disconnected pairs occupy separate bands and a citation cycle keeps its arrows',()=>{
  const links=[cites('a','b'),cites('b','c'),cites('c','a'),cites('e','d'),cites('d','e')];
  const scope=mapScope(groupCitations({papers,links}).citation,ids);
  for (const width of [340,900]) {
    const {paths,dividers,centers}=mapGeometry(scope,width);
    assert.equal(dividers.length,1);
    assert.equal(paths.length,4);
    for (const {pair,start,end} of paths) {
      const above=centers.get(pair.source).y<dividers[0];
      assert.equal(start.y<dividers[0],above);
      assert.equal(end.y<dividers[0],above);
    }
    assert.equal(paths.filter(p=>p.pair.reciprocal).length,1);
  }
});

test('the complete six-paper graph has fifteen distinct reachable counts',()=>{
  const links=ids.flatMap((a,i)=>ids.slice(i+1).map(b=>both(a,b)));
  const scope=mapScope(groupCitations({papers,links}).coupling,ids);
  for (const width of [340,640,835,1100]) {
    const {paths,height}=mapGeometry(scope,width);
    assert.equal(paths.length,15);
    paths.forEach(({x,y},i)=>{
      assert.ok(x>=12 && x<=width-12 && y>=12 && y<=height-12);
      for (const other of paths.slice(0,i)) assert.ok(Math.hypot(x-other.x,y-other.y)>=24);
    });
  }
});
