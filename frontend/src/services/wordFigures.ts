import JSZip from 'jszip';

type Figure = { marker: string; png: Blob; width: number; height: number };
const mime = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document';
const imageRel = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/image';

function drawing(id: number, width: number, height: number) {
  // The backend's python-docx template has 6 × 9 inches of usable space.
  // Preserve the aspect ratio, allowing space for the paragraph and baseline.
  const emuPerPixel = 914400 * Math.min(1 / 96, 6 / width, 8.5 / height);
  const size = 'cx="' + Math.round(width * emuPerPixel) + '" cy="' + Math.round(height * emuPerPixel) + '"';
  const props = 'id="' + id + '" name="架构图 ' + id + '"';
  return [
    '<w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:drawing><wp:inline>',
    '<wp:extent ' + size + '/><wp:docPr ' + props + '/>',
    '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">',
    '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">',
    '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">',
    '<pic:nvPicPr><pic:cNvPr ' + props + '/><pic:cNvPicPr/></pic:nvPicPr>',
    '<pic:blipFill><a:blip r:embed="archFig' + id + '"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>',
    '<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext ' + size + '/></a:xfrm>',
    '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>',
    '</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>',
  ].join('');
}

// Only patch our own export endpoint's single-run paragraphs, never user-supplied XML.
export async function embedWordFigures(docx: Blob, images: Figure[]): Promise<Blob> {
  if (!images.length) return docx;
  const zip = await JSZip.loadAsync(await docx.arrayBuffer());
  const main = 'word/document.xml', rels = 'word/_rels/document.xml.rels', types = '[Content_Types].xml';
  let xml = await zip.file(main)?.async('string');
  let links = await zip.file(rels)?.async('string');
  const content = await zip.file(types)?.async('string');
  if (!xml || !links || !links.includes('</Relationships>') || !content || !content.includes('</Types>')) {
    throw new Error('Word 文档格式不完整，无法嵌入架构图。');
  }
  for (const [index, { marker, png, width, height }] of images.entries()) {
    const id = index + 1;
    const token = '<w:p><w:r><w:t>' + marker + '</w:t></w:r></w:p>';
    if (!marker || /[<>&]/.test(marker) || !xml.includes(token) || xml.indexOf(token) !== xml.lastIndexOf(token)) {
      throw new Error('无法定位第 ' + id + ' 张架构图，请检查文稿后重试。');
    }
    if (!png.size || ![width, height].every(n => Number.isFinite(n) && n > 0)) {
      throw new Error('第 ' + id + ' 张架构图无效，请重新生成。');
    }
    const target = 'media/architecture-' + id + '.png';
    xml = xml.replace(token, drawing(id, width, height));
    links = links.replace('</Relationships>', '<Relationship Id="archFig' + id + '" Type="' +
      imageRel + '" Target="' + target + '"/></Relationships>');
    zip.file('word/' + target, await png.arrayBuffer());
  }
  if (!content.includes('Extension="png"')) {
    zip.file(types, content.replace('</Types>', '<Default Extension="png" ContentType="image/png"/></Types>'));
  }
  zip.file(main, xml);
  zip.file(rels, links);
  return new Blob([await zip.generateAsync({ type: 'arraybuffer', compression: 'DEFLATE' })], { type: mime });
}
