import test from 'node:test';
import assert from 'node:assert/strict';
import { parseTable, chartDefaults, isRankingSample, rankingSample } from '../src/components/parseTable.ts';
import { candidates, example, getPoints } from '../src/components/experimentData.ts';

test('Excel TSV preserves quoted tabs, leading zeros, blank cells and a trailing empty field', () => {
  const { sheet, format } = parseTable('方案\tMAE\t得分\r\n"A\tB"\t  \t0\r\n001\t 3.2 \t');
  assert.equal(format, 'tsv');
  assert.deepEqual(sheet.columns, ['方案', 'MAE', '得分']);
  assert.deepEqual(sheet.rows, [['A\tB', null, '0'], ['001', '3.2', null]]);
});

test('quoted CSV handles commas, escaped quotes, embedded newlines and thousands separators', () => {
  const { sheet } = parseTable('组别,吞吐量\n"模型 ""A"", 初版","1,234.5"\n"模型\nB",980');
  assert.deepEqual(sheet.rows, [['模型 "A", 初版', '1,234.5'], ['模型\nB', '980']]);
  assert.equal(getPoints(sheet, 0, candidates(sheet), 0, 2)[0].values[0], 1234.5);
});

test('Markdown alignment markers are not data and escaped pipes stay in a single column', () => {
  const { sheet, format } = parseTable('| 模型 | 误差 | 得分 |\n| :--- | ---: | :---: |\n| A\\|B | 0.2 | 84% |');
  assert.equal(format, 'markdown');
  assert.deepEqual(sheet.columns, ['模型', '误差', '得分']);
  assert.deepEqual(sheet.rows, [['A|B', '0.2', '84%']]);
});

test('semicolon tables are detected without splitting commas in data', () => {
  const { sheet, format } = parseTable('名称;样本量\nA;1,500\nB;2,000');
  assert.equal(format, 'semicolon');
  assert.deepEqual(sheet.rows[1], ['B', '2,000']);
});

test('existing demo copied as TSV yields the same metric settings and chart points', () => {
  const text = [example.columns, ...example.rows].map(row => row.join('\t')).join('\n');
  const { sheet } = parseTable(text, 'tsv');
  const metrics = candidates(example);
  assert.deepEqual(candidates(sheet), metrics);
  assert.deepEqual(getPoints(sheet, 0, metrics, 0, 32), getPoints(example, 0, metrics, 0, 32));
});

test('missing, non-numeric and formula cells are not converted into zero or executed', () => {
  const { sheet } = parseTable('组别,误差,覆盖率\nA,1.2e-3,91%\nB,=1+2,0%\nC,,N/A', 'csv');
  const metrics = candidates(sheet);
  assert.equal(metrics[0].lower, true);
  assert.equal(metrics[1].unit, 'percent');
  assert.deepEqual(getPoints(sheet, 0, metrics, 0, 3).map(p => p.values), [[.0012, 91], [null, 0], [null, null]]);
});

test('empty, header-only and non-numeric input cannot replace a working chart', () => {
  for (const text of ['', '  \r\n', '模型,评分\n', '模型,备注\nA,无\nB,=1+2']) {
    assert.throws(() => parseTable(text));
  }
});

test('reject ragged rows and unmatched quotes instead of shifting values between columns', () => {
  for (const text of ['A,B,C\nx,1', 'A,B\nx,1,2', 'A,B\nx,1\n"y,2']) {
    assert.throws(() => parseTable(text, 'csv'));
  }
});

test('enforce row, column, cell count and cell length limits independently', () => {
  const table = (rows, columns) => Array.from({ length: columns }, (_, i) => 'c' + i).join('\t') +
    ('\n' + Array(columns).fill('1').join('\t')).repeat(rows);
  assert.equal(parseTable(table(5000, 2)).sheet.rows.length, 5000);
  assert.throws(() => parseTable(table(5001, 2)));
  assert.throws(() => parseTable(table(1, 101)));
  assert.throws(() => parseTable(table(1001, 100)));
  assert.throws(() => parseTable('模型,误差\n' + 'a'.repeat(4097) + ',1'));
});

test('ranking sample is a different dataset with three percentage series for eight epochs', () => {
  const { sheet } = parseTable('\uFEFF' + rankingSample);
  const settings = chartDefaults(sheet);
  assert.equal(settings.kind, 'line');
  assert.equal(settings.x, 0);
  assert.equal(sheet.rows.length, 8);
  assert.equal(settings.measures.length, 3);
  assert.ok(settings.measures.every(m => m.unit === 'percent' && !example.columns.includes(sheet.columns[m.column])));
  const points = getPoints(sheet, settings.x, settings.measures, 0, 120);
  assert.deepEqual(points[6].values, [56.5, 65.4, 47.3]);
  assert.ok(isRankingSample(sheet));
  sheet.rows[6][2] = '67';
  assert.ok(!isRankingSample(sheet));
});

test('defaults respect categorical labels, single metrics, mixed scales and chart limits', () => {
  const plan = text => chartDefaults(parseTable(text).sheet);
  assert.equal(plan('模型，得分\nA，12').kind, 'bar');
  assert.equal(plan('得分\t方案\n0.4\tA').x, 1);
  assert.equal(plan('得分\n0.4\n0.5').x, -1);
  assert.equal(plan('模型   得分 (%)   耗时 (s)\nA   52   3').kind, 'heat');
  assert.equal(plan('name,a,b,c,d,e,f,g\nA,1,2,3,4,5,6,7').measures.length, 6);
  assert.throws(() => parseTable('1,2,3\n4,5,6'));
  assert.throws(() => parseTable('组别,得分\n"A\nA",3\nB,2,1'), /第 4 行/);
  assert.deepEqual(parseTable('\t分数\t分数\nA\t1\t2').sheet.columns, ['列 1', '分数', '分数 (2)']);
});
