import test from 'node:test';
import assert from 'node:assert/strict';
import { readerOutline, readableSections, displayHeading } from '../src/components/readerOutline.ts';

const row = (title, pageIndex = 0, level = 1) => ({ title, pageIndex, level });
const titles = rows => rows.map(r => r.title);

test('hide numbers on front and back matter only', () => {
  assert.equal(displayHeading('1 Abstract'), 'Abstract');
  assert.equal(displayHeading('I. 摘要'), '摘要');
  assert.equal(displayHeading('3.1 Method'), '3.1 Method');
  assert.equal(displayHeading('7 References'), 'References');
});

test('stop at references without removing stored appendix sections', () => {
  const parsed = [row('摘要'), row('1 引言'), row('参考文献', 5), row('A 证明', 6)];
  const outline = readerOutline([], parsed);
  assert.deepEqual(titles(outline), ['摘要','1 引言','参考文献']);
  assert.equal(parsed.length, 4);
  assert.deepEqual(titles(readableSections(parsed.map((s,id) =>
    ({...s, id, heading_detected:true, page_start:s.pageIndex})), outline)), titles(outline));
});

test('combine printed numbering and precise destinations', () => {
  const bookmarks = [row('Method',1,0),row('Setup',2),row('Metrics',3),row('Results',4),row('Appendix A',8)];
  bookmarks[1].destination = { y: 252 };
  const parsed = [row('Abstract'),row('2 Method',1),row('2.1 Setup',2,2),row('2.3 Results',4,2),row('References',6)];
  const outline = readerOutline(bookmarks, parsed);
  assert.deepEqual(titles(outline), ['Abstract','2 Method','2.1 Setup','2.2 Metrics','2.3 Results','References']);
  assert.deepEqual(outline[2].destination,{ y: 252 });
  assert.equal(outline[2].level,1);
});

test('keep short bookmark outlines when only references were extracted', () => {
  const marks = [row('Introduction',0,0),row('Discussion',1,0),row('Supplementary Material',3,0)];
  assert.deepEqual(titles(readerOutline(marks,[row('References',2)])), ['Introduction','Discussion','References']);
  assert.deepEqual(titles(readerOutline(marks,[])), ['Introduction','Discussion']);
});
