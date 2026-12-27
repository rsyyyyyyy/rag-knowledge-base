import type { Source } from '../services/api';

export interface EvidenceSelection {
  selectionId?: number;
  index: number;
}

// The navigation list is file-wide. Only the current citation contributes a PDF overlay.
export function pdfEvidence(
  sources: Source[], totalPages: number, selectionId?: number,
  focusedCitation?: number, selected?: EvidenceSelection,
) {
  const evidence = sources.flatMap((source, index) => {
    const pageIndex = source.page_index;
    if (pageIndex === undefined || !Number.isInteger(pageIndex) || pageIndex < 0 || pageIndex >= totalPages) {
      return [];
    }
    const rects = source.rects ?? [];
    const top = rects.length ? Math.min(...rects.map(rect => rect[1])) : 0;
    const bottom = rects.length ? Math.max(...rects.map(rect => rect[3])) : 1;
    const centerX = rects.length
      ? (Math.min(...rects.map(rect => rect[0])) + Math.max(...rects.map(rect => rect[2]))) / 2
      : 0.5;
    return [{
      index, pageIndex, top, centerY: (top + bottom) / 2, centerX, rects,
      outline: !!source.preview_outline,
      number: source.citation_number,
      label: source.object_label,
      precision: !rects.length ? '仅页码' : source.citation_precision === 'fragment' ? '片段高亮' : '原文高亮',
    }];
  }).sort((a, b) => a.pageIndex - b.pageIndex || a.top - b.top);
  // A new click in the answer supersedes any earlier switch in the preview toolbar.
  const localSelection = selected?.selectionId === selectionId ? selected : undefined;
  const target = (localSelection && evidence.find(item => item.index === localSelection.index))
    ?? (focusedCitation === undefined ? evidence[0] : evidence.find(item => item.number === focusedCitation));
  return { evidence, target, localSelection };
}
