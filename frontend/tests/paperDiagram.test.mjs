import test from 'node:test';
import assert from 'node:assert/strict';
import ELK from 'elkjs';
import { arrange, crossesBlock, blocksFor, moveBlock, stageHeadings, overlap, mermaidSource } from '../src/components/paperDiagram.ts';
import { figureMarkdown, manuscriptFigures, prepareWordFigures } from '../src/components/manuscriptFigures.ts';

const engine = new ELK();
function model(names, pairs) {
  return {nodes:names.map((label,i)=>({id:'N'+(i+1),label,stage:i<4?'输入与编码':i<7?'时空建模':'预测',kind:i===2?'encoder':'process'})),
    edges:pairs.map(([a,b])=>({from:'N'+a,to:'N'+b}))};
}
const traffic = model(['历史车流','路网邻接矩阵','时序卷积','图卷积','时空融合','时间注意力','残差相加','回归头','未来车流'],
  [[1,3],[2,4],[3,5],[4,5],[5,6],[5,7],[6,7],[7,8],[8,9]]);
const loop = model(['测量','状态估计','控制器','执行器','反馈','输出'],[[1,2],[2,3],[3,4],[4,5],[5,2],[4,6]]);
const retrieval = model(['Query','Encoder','Retriever','Reranking','Context','Generator','Response'],
  [[1,2],[2,3],[3,4],[4,5],[5,6],[1,6],[6,7]]);
for(const [name,spec] of Object.entries({traffic,loop,retrieval})) test(name+' supports both directions, routing and export', async()=>{
  for(const d of ['TB','LR','auto']) {
    const graph=await arrange(spec,d,'double',engine);
    assert.equal(overlap(graph.nodes),false);
    assert.equal(crossesBlock(graph),false);
    assert.ok(stageHeadings(graph).length>0);
    assert.equal(graph.edges.length,spec.edges.length);
    for(const {points} of graph.edges) {
      assert.ok(points.length>=2);
      for(const [i,p] of points.entries()) {
        assert.ok(p.x>=0 && p.x<=graph.width && p.y>=0 && p.y<=graph.height);
        if(i) assert.ok(p.x===points[i-1].x||p.y===points[i-1].y);
      }
    }
    const body=figureMarkdown(graph);
    assert.deepEqual(manuscriptFigures(body)[0]?.graph,graph);
    assert.deepEqual(prepareWordFigures(body,'title').images[0].graph,graph);
    assert.equal(mermaidSource(graph).match(/ --> /g).length,spec.edges.length);
  }
});
test('movement and custom colors survive manuscript editing',async()=>{
  const spec=structuredClone(traffic);
  spec.nodes[2].tone='violet';
  const first=await arrange(spec,'LR','single',engine);
  const second=moveBlock(first,'N3',5,6);
  assert.notDeepEqual(second.nodes,first.nodes);
  assert.notDeepEqual(second.edges,first.edges);
  const body=figureMarkdown(second);
  assert.deepEqual(manuscriptFigures(body)[0].graph,second);
  assert.equal(manuscriptFigures(body.replace('violet','url(bad)')).length,0);
  assert.equal(manuscriptFigures(body.replace('N1 --> N3','N1 --> N7')).length,0);
});
test('bounded diagram import rejects bad labels, self-links and missing endpoints',()=>{
  for(const bad of ['<script>','url(#a)','\\input{a}', 'a'.repeat(51),'']) {
    assert.throws(()=>blocksFor(model([bad,'B'],[[1,2]])));
  }
  for (const links of [[[1,1]],[[2,3]],[[1,2],[1,2]]]) assert.throws(()=>blocksFor(model(['A','B'],links)));
});
