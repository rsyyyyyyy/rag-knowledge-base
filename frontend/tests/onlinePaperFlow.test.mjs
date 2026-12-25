import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareOnlinePaper } from '../src/components/onlinePaperFlow.ts';

const paper = {
  id: 'W123', title: 'A paper about star formation', source_url: 'https://openalex.org/W123',
  can_download: true, abstract: 'Short summary.',
};

test('abstract-only reading never downloads a PDF or submits a paper to the library', async () => {
  const item = { ...paper, can_download: false };
  const result = await prepareOnlinePaper(item, 'abstract', {});
  assert.equal(result.kind, 'reading');
  assert.deepEqual(result.attachment, {
    basis: 'abstract', text: paper.abstract, filename: paper.title, sourceUrl: paper.source_url,
  });
  await assert.rejects(prepareOnlinePaper(item, 'save', {}), /开放 PDF/);
  await assert.rejects(prepareOnlinePaper({ ...item, abstract: '' }, 'abstract', {}), /暂无可用摘要/);
});

test('temporary PDF reading uses the exact work, parses its text and keeps the source', async () => {
  const file = new File(['body'], 'source.pdf');
  const result = await prepareOnlinePaper(paper, 'pdf', {
    downloadOnlinePaper: async value => { assert.equal(value.id, paper.id); return file; },
    parseFileOnly: async value => { assert.equal(value, file); return { text: 'Paper text.' }; },
  });
  assert.equal(result.kind, 'reading');
  assert.deepEqual(result.attachment, {
    basis: 'pdf', text: 'Paper text.', filename: paper.title, sourceUrl: paper.source_url,
  });
});

test('a failed PDF read explicitly falls back to an available abstract, never to a fabricated full text', async () => {
  const unavailable = { downloadOnlinePaper: async () => { throw new Error('下载失败'); } };
  const scan = { downloadOnlinePaper: async () => ({}), parseFileOnly: async () => ({text:'  '}) };
  for (const client of [unavailable, scan]) {
    const result = await prepareOnlinePaper(paper, 'pdf', client);
    assert.equal(result.attachment.basis, 'abstract');
    assert.match(result.notice, /仅提供摘要/);
  }
  await assert.rejects(prepareOnlinePaper({ ...paper, abstract: '' }, 'pdf', unavailable), /下载失败/);
  await assert.rejects(prepareOnlinePaper(paper, 'save', unavailable), /下载失败/);
});

test('only explicit import uploads a PDF and duplicate imports keep the original document ID', async () => {
  const result = await prepareOnlinePaper(paper, 'save', {
    downloadOnlinePaper: async () => 'pdf',
    uploadDocument: async file => {
      assert.equal(file, 'pdf');
      return { document_id: 'existing', duplicate: true };
    },
  });
  assert.deepEqual(result, { kind: 'saved', documentId: 'existing', duplicate: true });
});
