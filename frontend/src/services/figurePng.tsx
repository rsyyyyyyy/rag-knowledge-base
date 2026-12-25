import { flushSync } from 'react-dom';
import { createRoot } from 'react-dom/client';
import ArchitectureSvg from '../components/ArchitectureSvg';
import type { Architecture } from '../components/architectureLayout';
import { embedWordFigures } from './wordFigures';

// Use the same SVG as the editor, including when exporting a collapsed note or
// editing the Markdown. Render only known shape elements, never pasted markup.
export async function renderPng(graph: Architecture, targetWidth?: number): Promise<Blob> {
  const rootNode = document.createElement('div');
  const root = createRoot(rootNode);
  let source: string;
  try {
    flushSync(() => root.render(<ArchitectureSvg graph={graph} />));
    source = new XMLSerializer().serializeToString(rootNode.firstElementChild!);
  } finally {
    root.unmount();
  }
  const url = URL.createObjectURL(new Blob([source], { type: 'image/svg+xml;charset=utf-8' }));
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const scale = targetWidth ? Math.min(targetWidth / graph.width, 7500 / Math.max(graph.width,graph.height),
      Math.sqrt(24000000 / (graph.width * graph.height))) : Math.min(3, 3600 / Math.max(graph.width, graph.height));
    const canvas = document.createElement('canvas');
    canvas.width = Math.ceil(graph.width * scale);
    canvas.height = Math.ceil(graph.height * scale);
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('无法创建架构图画布。');
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    const png = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/png'));
    if (!png) throw new Error('无法生成架构图图片。');
    return png;
  } finally {
    URL.revokeObjectURL(url);
  }
}

export async function addWordImages(file: Blob, figures: { marker: string; graph: Architecture }[]) {
  const images = [];
  for (const { marker, graph } of figures) {
    images.push({ marker, width: graph.width, height: graph.height, png: await renderPng(graph) });
  }
  return embedWordFigures(file, images);
}
