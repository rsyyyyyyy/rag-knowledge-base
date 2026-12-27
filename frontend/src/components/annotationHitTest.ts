import type { PdfAnnotation } from '../services/api';
import { underlineRows } from './underlineRows.ts';

export type AnnotationHit = { annotation: PdfAnnotation; top: number; bottom: number };

// The drawn marks ignore pointer events so PDF text remains selectable.
// Match both clicks and hovers against the same page-relative geometry.
export function annotationHitTest(annotations: PdfAnnotation[]) {
  const pages = new Map<number, { annotation: PdfAnnotation; rows: PdfAnnotation['rects'] }[]>();
  for (const annotation of annotations) {
    const items = pages.get(annotation.page_index) ?? [];
    items.push({ annotation, rows: annotation.kind === 'underline' ? underlineRows(annotation.rects) : annotation.rects });
    pages.set(annotation.page_index, items);
  }
  return (event: MouseEvent, notesOnly = false): AnnotationHit | undefined => {
    const page = (event.target as Element).closest<HTMLElement>('[data-pdf-page]');
    if (!page) return;
    const items = pages.get(Number(page.dataset.pdfPage) - 1);
    if (!items) return;
    const bounds = page.getBoundingClientRect();
    const x = (event.clientX - bounds.left) / bounds.width;
    const y = event.clientY - bounds.top;
    for (let i = items.length - 1; i >= 0; i--) {
      const { annotation, rows } = items[i];
      if (notesOnly && !annotation.note?.trim()) continue;
      const extra = annotation.kind === 'underline' ? 1 : 0;
      const row = rows.find(([l, t, r, b]) => x >= l && x <= r &&
        y >= t * bounds.height && y <= b * bounds.height + extra);
      if (row) return {
        annotation,
        top: bounds.top + row[1] * bounds.height,
        bottom: bounds.top + row[3] * bounds.height,
      };
    }
  };
}
