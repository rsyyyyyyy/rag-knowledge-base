import assert from 'node:assert/strict';
import test from 'node:test';
import JSZip from 'jszip';
import { embedWordFigures } from '../src/services/wordFigures.ts';

async function documentWith(...lines) {
  const zip = new JSZip();
  zip.file('[Content_Types].xml', '<Types></Types>');
  zip.file('word/_rels/document.xml.rels', '<Relationships><Relationship Id="rId1"/></Relationships>');
  zip.file('word/document.xml', '<w:body>' + lines.map(s => '<w:p><w:r><w:t>' + s + '</w:t></w:r></w:p>').join('') + '</w:body>');
  return new Blob([await zip.generateAsync({ type: 'arraybuffer' })]);
}

const figure = { marker: 'NEXUSFIGURE1END', width: 1200, height: 600, png: new Blob(['first']) };

test('Word export embeds multiple images in place and scales to the printable area', async () => {
  const other = { marker: 'NEXUSFIGURE2END', width: 600, height: 1200, png: new Blob(['second']) };
  const input = await documentWith(figure.marker, '保留正文 [1]', other.marker);
  const output = await embedWordFigures(input, [figure, other]);
  const zip = await JSZip.loadAsync(await output.arrayBuffer());
  const body = await zip.file('word/document.xml').async('string');
  assert.match(body, /r:embed="archFig1".*保留正文 \[1\].*r:embed="archFig2"/);
  assert.doesNotMatch(body, /NEXUSFIGURE/);
  assert.match(body, /wp:extent cx="5486400" cy="2743200"/);
  assert.match(body, /wp:extent cx="3886200" cy="7772400"/);
  assert.equal((await zip.file('[Content_Types].xml').async('string')).match(/image\/png/g).length, 1);
  const rels = await zip.file('word/_rels/document.xml.rels').async('string');
  assert.match(rels, /Id="rId1".*Id="archFig1".*architecture-1.png.*Id="archFig2".*architecture-2.png/);
  assert.equal(await zip.file('word/media/architecture-1.png').async('string'), 'first');
  assert.equal(await zip.file('word/media/architecture-2.png').async('string'), 'second');
});

test('Word export rejects missing or duplicate markers and preserves plain documents', async () => {
  const doc = await documentWith('正文 ' + figure.marker);
  assert.equal(await embedWordFigures(doc, []), doc);
  await assert.rejects(embedWordFigures(doc, [figure]), /无法定位/);
  await assert.rejects(embedWordFigures(await documentWith(figure.marker, figure.marker), [figure]), /无法定位/);
});
