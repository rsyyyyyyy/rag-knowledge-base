// Run in frontend with node --test tests/visualStream.test.mjs (Node 22.18+).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readVisualStream } from '../src/services/visualStream.ts';

test('decodes split UTF-8 and dispatches progress and evidence before completion', async () => {
  const updates = [
    { type: 'status', message: '检索正文' },
    { type: 'evidence', sources: [{ page_index: 4, excerpt: '正文' }] },
    { type: 'delta', text: '答案【证据2】\n' },
  ];
  const done = { type: 'done', result: { answer: '答案[2](#evidence-2)' } };
  let source;
  const stream = new ReadableStream({ start(controller) { source = controller; } });
  const seen = [];
  const pending = readVisualStream(new Response(stream), event => {
    seen.push(event);
    if (event.type === 'delta') source.enqueue(new TextEncoder().encode(JSON.stringify(done) + '\n'));
  });
  const bytes = new TextEncoder().encode(updates.map(event => JSON.stringify(event)).join('\r\n\n') + '\n');
  for (const byte of bytes) source.enqueue(Uint8Array.of(byte));
  assert.deepEqual(await pending, done);
  assert.deepEqual(seen, updates);
});

test('retains an explicit partial error without a final newline', async () => {
  const partial = { type: 'error', message: '超时', partial: { answer: '回答的一部分' } };
  const data = '{"type":"delta","text":"回答"}\n' + JSON.stringify(partial);
  const updates = [];
  assert.deepEqual(await readVisualStream(new Response(data), event => updates.push(event)), partial);
  assert.deepEqual(updates, [{ type: 'delta', text: '回答' }]);
});

test('truncated streams and invalid events never masquerade as completed answers', async () => {
  const run = data => readVisualStream(new Response(data), () => {});
  await assert.rejects(run('{"type":"delta","text":"半句"}\n'), /中断/);
  await assert.rejects(run('{"type":"evidence","sources":false}\n'), /格式异常/);
  await assert.rejects(run('<html>error</html>'), /格式异常/);
});
