import test from 'node:test';
import assert from 'node:assert/strict';
import { citationRows, underlineRows } from '../src/components/underlineRows.ts';

test('SWE-bench selection produces one underline per line for nested text boxes', () => {
  const rects = [
    [.43691,.42583,.48929,.44011], [.48928,.42673,.49381,.43930],
    [.48928,.42583,.49381,.44011], [.49939,.42673,.76487,.43930],
    [.49939,.42583,.76487,.44011], [.23510,.44052,.76496,.45309],
    [.23510,.43962,.76496,.45390], [.23510,.45331,.50882,.46759],
  ];
  const original = structuredClone(rects);
  assert.deepEqual(underlineRows(rects), [
    [.43691,.42583,.76487,.44011], [.23510,.43962,.76496,.45390], [.23510,.45331,.50882,.46759]
  ]);
  assert.deepEqual(rects, original);
});
test('keep columns separate and preserve partial words', () => {
  assert.deepEqual(underlineRows([[.55,.1,.6,.12],[.1,.1,.45,.12]]), [[.1,.1,.45,.12],[.55,.1,.6,.12]]);
  assert.deepEqual(underlineRows([]), []);
});

test('citation highlight joins adjacent words but leaves columns and omitted text clear', () => {
  const words = [
    [.315357,.381832,.349479,.394411], [.235075,.381832,.285801,.394411],
    [.290434,.381832,.310725,.394411], [.358,.3819,.392,.3944],
    [.55,.381832,.60,.394411], [.235075,.40,.285801,.413],
    [.235075,.381832,.285801,.394411],
  ];
  const original = structuredClone(words);
  assert.deepEqual(citationRows(words), [
    [.235075,.381832,.392,.394411], [.55,.381832,.60,.394411],
    [.235075,.40,.285801,.413],
  ]);
  assert.deepEqual(words, original);
});
