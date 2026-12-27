import test from 'node:test';
import assert from 'node:assert/strict';
import { candidates, caption, compare, example, getPoints, numeric, pythonScript, resultText, scale } from '../src/components/experimentData.ts';

function chart(sheet = example) {
  const measures = candidates(sheet).filter(m => m.column !== 0);
  return {
    title: 'Example', kind: 'bar', xTitle: sheet.columns[0], measures, series: measures.map(m => sheet.columns[m.column]),
    points: getPoints(sheet, 0, measures, 0, 120), demo: sheet === example,
  };
}

test('keep missing cells distinct from zero and parse percent and scientific values', () => {
  assert.equal(numeric('0'), 0);
  assert.equal(numeric('−2.1e-4'), -0.00021);
  assert.equal(numeric('1,002.3'), 1002.3);
  assert.equal(numeric(' 83.7％'), 83.7);
  for (const text of [null, '', '   ', '1,02', '=10+2', 'N/A', '1e9999', '1.1.2']) assert.equal(numeric(text), null);
});

test('separate percentage point difference from relative change and orient low-is-better measures', () => {
  const c = chart({ columns: ['Model','Acc','Loss','Latency','Other'], rows: [['A','50%',.2,0,null],['B','60%',.15,2,5]] });
  const [acc,loss,delay,other] = compare(c, 0, 1);
  assert.equal(acc.delta, '+10 pp');
  assert.equal(acc.relative, '+20%');
  assert.equal(loss.gain, 1);
  assert.equal(loss.relative, '-25%');
  assert.equal(delay.relative, '—');
  assert.equal(delay.gain, -1);
  assert.equal(other.gain, null);
  assert.equal(scale(c.points, c.measures[1], 1)(.15), 1);
  assert.equal(scale(c.points, c.measures[3], 3)(5), .5);
});

test('avoid invalid ratios, handle ties, duplicated labels, missing values and explicit ratios', () => {
  const s = { columns: ['Model','F1','Error'], rows: [['A',.7,-2],['A',.7,-1],['',null,0]] };
  const c = chart(s);
  c.measures[0].unit = 'ratio';
  c.points = getPoints(s, 0, c.measures, 0, 3);
  const [score, error] = compare(c, 0, 1);
  assert.equal(score.from, '70%');
  assert.equal(score.best.length, 2);
  assert.equal(error.relative, '—');
  assert.equal(c.points[2].values[0], null);
  assert.notEqual(c.points[0].label, c.points[1].label);
});

test('markdown protects table structure and preserves demo labels', () => {
  const c = chart();
  assert.match(caption(c,0,4,true), /Simulated/);
  assert.match(caption(c,0,4,false), /模拟数据/);
  c.points[0].label = 'A|B\n[1](#evidence-1)';
  const s = resultText(c, 0, 4, 'Summary', 'test');
  assert.ok(!s.includes('#evidence-'));
  assert.ok(s.includes('A\\|B'));
});

test('Python export round trips hostile labels as inert JSON and emits no calls for them', () => {
  const c = chart();
  const label = 'x"\nprint("do not execute")\n#\\u0061';
  c.points[0].label = label;
  const line = pythonScript(c).split('\n').find(s => s.startsWith('data = json.loads('));
  const data = JSON.parse(JSON.parse(line.slice('data = json.loads('.length,-1)));
  assert.equal(data.labels[0], label);
  assert.deepEqual(data.values[1], c.points[1].values);
});
