import assert from 'node:assert/strict';
import test from 'node:test';
import { readChatStream } from '../src/services/chatStream.ts';

const progress = { type: 'progress', stage: 'assessment', round: 0, message: '核对证据' };
const visual = { ...progress, stage: 'read_visual', round: 2, message: '查看表格' };
const source = {
  id: 'document', filename: 'example.pdf', excerpt: 'Table 3', version_id: 'v1',
  object_kind: 'table', object_id: 't3', object_label: '表 3', preview_outline: true,
  citation_number: 1, page_index: 4, rects: [[.1, .12, .5, .33]],
};
const encode = events => events.map(e => JSON.stringify(e)).join('\r\n\n');

test('progress reaches the pending reply before output, without corrupting split UTF-8 or citations', async () => {
  const events = [
    progress, visual, { type: 'text', content: '结论' }, progress, { type: 'verifying_citations' },
    { type: 'sources', sources: [source] }, { type: 'answer', content: '结论[1](#evidence-1)' },
    { type: 'end', route: 'evidence', token_usage: 4530 },
  ];
  const body = new ReadableStream({
    start(controller) {
      for (const byte of new TextEncoder().encode(encode(events))) controller.enqueue(Uint8Array.of(byte));
      controller.close();
    },
  });
  const seen = [];
  await readChatStream(new Response(body), chunk => seen.push(chunk),
    (...args) => seen.push(args), () => seen.push('verifying'), event => seen.push(event));
  assert.deepEqual(seen, [
    progress, visual, '结论', 'verifying', [[source], 4530, '结论[1](#evidence-1)', 'evidence'],
  ]);
});

test('legacy callers can omit progress, and terminal events do not require connection close', async () => {
  const seen = [];
  let cancelled = false;
  const body = new ReadableStream({
    start(controller) {
      const events = [progress, { type: 'text', content: '你好' }, { type: 'end', route: 'general' }];
      controller.enqueue(new TextEncoder().encode(encode(events) + '\n'));
    },
    cancel() { cancelled = true; },
  });
  await readChatStream(new Response(body), text => seen.push(text), (...args) => seen.push(args));
  assert.deepEqual(seen, ['你好', [[], 0, undefined, 'general']]);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(cancelled, true);
});

test('interrupted replies reject without delivering an answer or leaking progress into the next stream', async () => {
  const seen = [];
  const read = body => readChatStream(new Response(body), assert.fail,
    (...args) => seen.push(args), undefined, event => seen.push(event));
  await assert.rejects(read(encode([progress, { type: 'error', message: '读取失败' }])), /读取失败/);
  await assert.rejects(read(encode([visual])), /中断/);
  await read(encode([{ type: 'answer', content: '没有找到依据' }, { type: 'end' }]));
  assert.deepEqual(seen, [progress, visual, [[], 0, '没有找到依据', undefined]]);
});
