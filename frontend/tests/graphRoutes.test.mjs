import assert from 'node:assert/strict';
import test from 'node:test';
import { layoutConceptRows, layoutMethodRows } from '../src/components/methodLayout.ts';
import { conceptRoutes, rowCurve } from '../src/components/graphRoutes.ts';

const point = (id, kind, w = 126, h = 40) => ({ id, kind, label: id, text: id, x:0, y:0, w, h });
const link = (source, target, kind) => ({ id:source+'-'+target, source, target, kind, label:kind });
function sample() {
  const papers = Array.from({length:8}, (_,i) => point('p'+i, 'paper', 90+i*7, 44));
  const questions = papers.map((_,i) => point('q'+i, 'problem', 102+i*8, i%2 ? 46 : 38));
  const topics = Array.from({length:5}, (_,i) => point('t'+i,'topic'));
  const links = papers.map(p => link(p.id, 'q'+p.id[1], 'addresses'));
  for (const [i, ids] of ['012346','3','4','5','57'].entries()) {
    for (const id of ids) links.push(link('p'+id, 't'+i, 'studies'));
  }
  return { nodes:[...papers, ...questions, ...topics], links };
}

function clearLanes(points, links) {
  const routes = conceptRoutes(points, links);
  const tips = new Set();
  assert.equal(routes.size, links.length);
  for (const {start,end} of routes.values()) {
    const curve = rowCurve(start,end);
    assert.deepEqual(curve.pointAt(0),start);
    assert.deepEqual(curve.pointAt(1),end);
    for (const pt of [start,end]) {
      const key = pt.x+','+pt.y;
      assert.ok(!tips.has(key), 'shared port '+key);
      tips.add(key);
    }
    for (let k=1;k<30;k++) {
      const {x,y} = curve.pointAt(k/30);
      for (const p of points) {
        assert.ok(Math.abs(p.x-x)>=p.w/2 || Math.abs(p.y-y)>=p.h/2, 'edge passes through '+p.id);
      }
    }
  }
  return routes;
}

test('eight papers have distinct rows, aligned questions and separated topic arrows', () => {
  for (const w of [440,960,1450]) {
    const {nodes,links} = sample();
    const points = layoutConceptRows(nodes, links, w, 490);
    const papers = points.filter(p=>p.kind==='paper');
    assert.equal(new Set(papers.map(p=>p.x)).size,1);
    assert.equal(new Set(papers.map(p=>p.y)).size,8);
    const routes = clearLanes(points,links);
    const fans = [];
    for (const e of links) {
      const r = routes.get(e.id);
      if (e.kind==='addresses') assert.equal(r.start.y, r.end.y);
      else fans.push(r);
    }
    fans.sort((a,b)=>a.start.y-b.start.y);
    for(let i=1;i<fans.length;i++)assert.ok(fans[i].end.y>fans[i-1].end.y,'topic lines crossed');
  }
});

test('mixed method groups stay beside their papers and other connections keep separate ports', () => {
  const {nodes,links} = sample();
  nodes.push(point('shared','method'));
  const methodLinks = nodes.filter(n=>n.kind==='paper').map(p=>link(p.id,'shared','uses'));
  const points = layoutMethodRows(nodes,[...links,...methodLinks],950,490,new Set());
  clearLanes(points,links.filter(e=>e.kind!=='addresses'));
  const rows = points.filter(v=>v.kind==='paper').sort((a,b)=>a.y-b.y);
  let floor = -Infinity;
  for (const paper of rows) {
    const q = points.find(v=>v.id==='q'+paper.id[1]);
    assert.equal(q.x,paper.x);
    assert.ok(paper.y-paper.h/2>floor);
    assert.ok(q.y-q.h/2 > paper.y+paper.h/2);
    floor = q.y+q.h/2;
  }
  for (const p of points.filter(p=>p.bundle)) {
    const paper = rows.find(v=>v.id===p.bundle.paperId);
    assert.ok(p.y>paper.y && p.y<points.find(v=>v.id==='q'+paper.id[1]).y);
    assert.ok(p.x>0);
  }
});

test('a shared question stays connected to both papers when methods are visible', () => {
  const nodes = [point('a','paper'),point('b','paper'),point('q','problem'),point('m','method')];
  const links = [link('a','q','addresses'),link('b','q','addresses')];
  const points = layoutMethodRows(nodes,[...links,link('a','m','uses')],900,450,new Set());
  assert.equal(points.filter(p=>p.id==='q').length,1);
  clearLanes(points,links);
});

test('dragging reorders endpoints, and paper comparisons stay on the free routing path', () => {
  const a=point('a','paper'), b=point('b','paper'), t=point('t','metric');
  const edges=[link('a','t','measures'),link('b','t','measures'),link('a','b','compares')];
  const points=layoutConceptRows([a,b,t],edges,820,460);
  a.y=b.y+90;
  const routes=conceptRoutes(points,edges);
  assert.equal(routes.size,2);
  assert.ok(routes.get('a-t').end.y > routes.get('b-t').end.y);
  t.x=a.x;
  assert.equal(conceptRoutes(points,edges).size,0);
});
