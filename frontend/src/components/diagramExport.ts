import { mmWidth } from './paperDiagram';
import type { Architecture } from './architectureLayout';
import { renderPng } from '../services/figurePng';

export async function exportDiagram(svg: SVGSVGElement, graph: Architecture, format: 'pdf' | 'png' | 'svg') {
  const width = mmWidth(graph.paper);
  const height = width * graph.height / graph.width;
  let blob: Blob;
  if (format === 'svg') {
    const copy = svg.cloneNode(true) as SVGSVGElement;
    copy.setAttribute('width', width + 'mm');
    copy.setAttribute('height', height.toFixed(3) + 'mm');
    copy.querySelectorAll('[stroke-dasharray], [stroke="transparent"]').forEach(el => el.remove());
    copy.querySelectorAll('[data-route] path').forEach(el => {
      el.setAttribute('stroke', '#344963');
      el.setAttribute('stroke-width', '1.65');
    });
    blob = new Blob([new XMLSerializer().serializeToString(copy)], {type:'image/svg+xml;charset=utf-8'});
  } else {
    blob = await renderPng(graph, Math.round(width / 25.4 * 600));
    if (format === 'pdf') {
      // Embed the same high-resolution rendering so CJK labels need no installed PDF fonts.
      const { PDFDocument } = await import('pdf-lib');
      const pdf = await PDFDocument.create();
      const image = await pdf.embedPng(await blob.arrayBuffer());
      const page = pdf.addPage([width/25.4*72,height/25.4*72]);
      page.drawImage(image, { ...page.getSize(), x:0, y:0 });
      blob = new Blob([new Uint8Array(await pdf.save())], {type:'application/pdf'});
    }
  }
  const url=URL.createObjectURL(blob);
  const link=document.createElement('a');
  link.download='architecture.' + format;
  link.href=url;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),30000);
}
