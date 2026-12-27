import test from 'node:test';
import assert from 'node:assert/strict';
import ELK from 'elkjs';
import { candidates, compare, getPoints, scale, caption, pythonScript } from '../src/components/experimentData.ts';
import { parseTable, rankingSample, isSimulation } from '../src/components/parseTable.ts';
import { arrange } from '../src/components/paperDiagram.ts';
import { figureMarkdown, manuscriptFigures, prepareWordFigures } from '../src/components/manuscriptFigures.ts';

function makeChart(sheet, measures = candidates(sheet)) {
  return { measures, title:'A', xTitle:'Case', kind:'heat', series:measures.map(m => sheet.columns[m.column]),
    points:getPoints(sheet, 0, measures, 0, 32), demo:isSimulation(sheet) };
}

test('explicit preferences override metric names and contradictions need confirmation', () => {
  const {sheet} = parseTable('模型,误差降低率 (%) ↑,Accuracy ↓,CO2变化,Weight ↑↓\nA,10,78,5,0.3\nB,20,79,3,0.4');
  const chart = makeChart(sheet);
  const [delta,acc,co2,weight] = compare(chart,0,1);
  assert.equal(delta.best[0].label, 'B');
  assert.equal(acc.best[0].label, 'A');
  assert.equal(scale(chart.points, chart.measures[0], 0)(20), 1);
  assert.deepEqual(co2.best, []);
  assert.deepEqual(weight.best, []);
  assert.equal(co2.gain,null);
});

test('ambiguous percentage columns block ranking until scale decision, avoiding double conversion', () => {
  const {sheet} = parseTable('Region,Recall\nA,80%\nB,0.9');
  const [m] = candidates(sheet);
  assert.equal(m.unitPending,true);
  assert.equal(compare(makeChart(sheet),0,1)[0].gain,null);
  const ratio = makeChart(sheet,[{...m,unit:'ratio',unitPending:false}]);
  assert.equal(compare(ratio,0,1)[0].delta,'+10 pp');
  assert.equal(compare(makeChart(sheet,[{...m,unit:'percent',unitPending:false}]),0,1)[0].delta,'-79.1 pp');
  const bare = parseTable('Country,Accuracy (%)\nA,80\nB,0.9').sheet;
  const [measure] = candidates(bare);
  assert.equal(measure.unitPending,true);
  const mixed = makeChart(bare,[{...measure,unit:'mixed',unitPending:false}]);
  assert.equal(compare(mixed,0,1)[0].delta,'+10 pp');
});

test('header-free imports and edited demos preserve row count and provenance', () => {
  assert.equal(parseTable('A,10\nB,20','auto',false).sheet.rows[0][1], '10');
  assert.equal(parseTable('A,10\nB,20','auto','auto').sheet.rows.length,2);
  assert.equal(parseTable('Region,2025\nWest,10','auto',true).sheet.rows.length,1);
  const {sheet} = parseTable(rankingSample.replace('训练轮次','Epoch'));
  assert.equal(isSimulation(sheet),true);
  sheet.simulated = true;
  sheet.rows[0][1] = '77';
  const chart = makeChart(sheet, candidates(sheet).slice(1));
  assert.match(caption(chart,0,1,false), /模拟数据/);
  assert.match(pythonScript(chart), /Simulated data/);
  assert.match(caption({...chart,demo:false,cached:true},0,1,false), /未核验.*公式缓存/);
});

test('swapped arrow endpoints cannot silently enter preview or Word from layout metadata', async () => {
  const graph = await arrange({nodes:[{id:'N1',label:'Sensor'},{id:'N2',label:'Recorder'}],
    edges:[{from:'N1',to:'N2'}]}, 'LR','double',new ELK());
  assert.equal(prepareWordFigures(figureMarkdown(graph),'A').images.length,1);
  graph.edges[0].points.reverse();
  const corrupt = figureMarkdown(graph);
  assert.match(corrupt, /N1 --> N2/);
  assert.deepEqual(manuscriptFigures(corrupt),[]);
  assert.deepEqual(prepareWordFigures(corrupt,'A').images,[]);
});
