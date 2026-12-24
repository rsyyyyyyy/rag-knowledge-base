import {
  getDocument, GlobalWorkerOptions, TextLayer,
  type PDFPageProxy, type PDFDocumentProxy,
} from 'pdfjs-dist';
// Bundle as a JS worker. Some Windows static hosts serve .mjs as text/plain.
import workerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?worker&url';
import { Fragment, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import type {
  AnnotationDraft, AnnotationKind, PdfAnnotation, Source,
} from '../services/api';

GlobalWorkerOptions.workerSrc = workerUrl;
const zoomButton = 'size-7 rounded-md text-base hover:bg-white disabled:opacity-40 dark:hover:bg-slate-700';

const assetRoot = '../../node_modules/pdfjs-dist/';
const cMaps = import.meta.glob<string>('../../node_modules/pdfjs-dist/cmaps/*.bcmap', {
  query: '?url&no-inline', import: 'default',
});
const standardFonts = import.meta.glob<string>('../../node_modules/pdfjs-dist/standard_fonts/*.{pfb,ttf}', {
  query: '?url&no-inline', import: 'default',
});

async function readPdfAsset(url: (() => Promise<string>) | undefined, name: string) {
  if (!url) throw new Error('PDF asset unavailable: ' + name);
  const response = await fetch(await url());
  if (!response.ok) throw new Error('PDF asset could not be read: ' + name);
  return new Uint8Array(await response.arrayBuffer());
}

class CMapReader {
  async fetch({ name }: { name: string }) {
    const data = await readPdfAsset(cMaps[assetRoot + 'cmaps/' + name + '.bcmap'], name);
    return { cMapData: data, isCompressed: true };
  }
}

class StandardFontReader {
  fetch({ filename }: { filename: string }) {
    return readPdfAsset(standardFonts[assetRoot + 'standard_fonts/' + filename], filename);
  }
}

export interface PdfPageJump {
  pageIndex: number;
  title?: string;
  destination?: { x?: number; y?: number };
}

interface PdfBookmark extends PdfPageJump {
  title: string;
  level: number;
}

export interface PdfNavigation {
  totalPages: number;
  bookmarks: PdfBookmark[];
}

async function readBookmarks(pdf: PDFDocumentProxy): Promise<PdfBookmark[]> {
  const bookmarks: PdfBookmark[] = [];
  type Outline = Awaited<ReturnType<PDFDocumentProxy['getOutline']>>;
  async function visit(items: Outline, level: number) {
    for (const item of items ?? []) {
      try {
        const destination = typeof item.dest === 'string' ? await pdf.getDestination(item.dest) : item.dest;
        const target = destination?.[0];
        const pageIndex = typeof target === 'number' ? target
          : target && typeof target === 'object' ? await pdf.getPageIndex(target) : -1;
        if (Number.isInteger(pageIndex) && pageIndex >= 0 && pageIndex < pdf.numPages && item.title.trim()) {
          const kind = destination?.[1]?.name;
          const x = kind === 'XYZ' || kind === 'FitR' ? destination?.[2]
            : kind === 'FitV' || kind === 'FitBV' ? destination?.[2] : undefined;
          const y = kind === 'XYZ' ? destination?.[3] : kind === 'FitR' ? destination?.[5]
            : kind === 'FitH' || kind === 'FitBH' ? destination?.[2] : undefined;
          bookmarks.push({ title: item.title, pageIndex, level, destination: {
            x: typeof x === 'number' && Number.isFinite(x) ? x : undefined,
            y: typeof y === 'number' && Number.isFinite(y) ? y : undefined,
          } });
        }
      } catch {
        // Some PDFs contain unresolved internal destinations.
      }
      await visit(item.items, level + 1);
    }
  }
  await visit(await pdf.getOutline(), 0);
  return bookmarks;
}

interface PdfReferencePreviewProps {
  url: string;
  sources: Source[];
  onError: () => void;
  onNavigation?: (navigation: PdfNavigation) => void;
  onPageChange?: (pageIndex: number) => void;
  pageJump?: PdfPageJump | null;
  selectionId?: number;
  focusedCitation?: number;
  annotations?: PdfAnnotation[];
  onCreateAnnotation?: (draft: AnnotationDraft) => Promise<void>;
}

type PageRect = NonNullable<Source['rects']>[number];
const emptyRects: PageRect[] = [];

interface AnnotationSelection {
  pageIndex: number;
  rects: [number, number, number, number][];
  quote: string;
}

function selectionRects(range: Range, pageRect: DOMRect): [number, number, number, number][] {
  const rects: [number, number, number, number][] = [];
  for (const clientRect of Array.from(range.getClientRects())) {
    if (clientRect.width < 1 || clientRect.height < 1) continue;
    const centerX = clientRect.left + clientRect.width / 2;
    const centerY = clientRect.top + clientRect.height / 2;
    if (centerX < pageRect.left || centerX > pageRect.right
      || centerY < pageRect.top || centerY > pageRect.bottom) continue;
    const x0 = Math.max(0, (clientRect.left - pageRect.left) / pageRect.width);
    const y0 = Math.max(0, (clientRect.top - pageRect.top) / pageRect.height);
    const x1 = Math.min(1, (clientRect.right - pageRect.left) / pageRect.width);
    const y1 = Math.min(1, (clientRect.bottom - pageRect.top) / pageRect.height);
    if (x1 - x0 < 0.002 || y1 - y0 < 0.002) continue;
    rects.push([x0, y0, x1, y1]);
  }
  return rects;
}

function PdfPage({
  page, pageNumber, ratio, requestPage, scroller, width, rects,
  annotations, annotationMode, onSelect,
}: {
  page?: PDFPageProxy;
  pageNumber: number;
  ratio: number;
  requestPage: (pageNumber: number) => Promise<PDFPageProxy>;
  scroller: HTMLDivElement | null;
  width: number;
  rects: PageRect[];
  annotations: PdfAnnotation[];
  annotationMode: AnnotationKind | null;
  onSelect?: (selection: AnnotationSelection) => void;
}) {
  const frame = useRef<HTMLDivElement>(null);
  const surface = useRef<HTMLDivElement>(null);
  const textLayer = useRef<HTMLDivElement>(null);
  const [nearViewport, setNearViewport] = useState(false);
  const [failed, setFailed] = useState(false);
  const natural = page?.getViewport({ scale: 1 });
  const naturalWidth = natural?.width;

  const finishTextSelection = () => {
    if (!annotationMode || !onSelect || !frame.current) return;
    const selection = window.getSelection();
    if (!selection || selection.isCollapsed || selection.rangeCount === 0) return;
    const pageRect = frame.current.getBoundingClientRect();
    if (!pageRect.width || !pageRect.height) return;
    const rects = selectionRects(selection.getRangeAt(0), pageRect);
    if (!rects.length) return;
    const quote = selection.toString().trim().replace(/\s+/g, ' ').slice(0, 2000);
    selection.removeAllRanges();
    onSelect({ pageIndex: pageNumber - 1, rects, quote });
  };

  useEffect(() => {
    const element = frame.current;
    if (!element || !scroller) return;
    // A jump during initial layout can enqueue both "left" and "entered" before
    // the observer fires. The first event then describes an obsolete viewport.
    let active = true;
    const observer = new IntersectionObserver(entries => {
      const latest = entries.at(-1);
      if (active && latest) setNearViewport(latest.isIntersecting);
    }, {
      root: scroller,
      rootMargin: '350px 0px',
    });
    observer.observe(element);
    const checkInitialPosition = requestAnimationFrame(() => {
      const root = scroller.getBoundingClientRect();
      const bounds = element.getBoundingClientRect();
      if (bounds.bottom >= root.top && bounds.top <= root.bottom) setNearViewport(true);
    });
    return () => {
      active = false;
      cancelAnimationFrame(checkInitialPosition);
      observer.disconnect();
    };
  }, [scroller]);

  useEffect(() => {
    if (!nearViewport || page) return;
    let active = true;
    void requestPage(pageNumber).catch(() => {
      if (active) setFailed(true);
    });
    return () => { active = false; };
  }, [nearViewport, page, pageNumber, requestPage]);

  useEffect(() => {
    const host = surface.current;
    if (!host) return;
    if (!nearViewport || !page || !naturalWidth) {
      host.replaceChildren();
      textLayer.current?.replaceChildren();
      return;
    }
    const viewport = page.getViewport({ scale: width / naturalWidth });
    const ratio = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(8_000_000 / (viewport.width * viewport.height)));
    const canvas = document.createElement('canvas');
    canvas.width = Math.ceil(viewport.width * ratio);
    canvas.height = Math.ceil(viewport.height * ratio);
    canvas.className = 'block h-full w-full';
    canvas.setAttribute('aria-hidden', 'true');

    let active = true;
    // Avoid starting a new canvas render for each pointer event during drag or wheel zoom.
    let render: ReturnType<PDFPageProxy['render']> | undefined;
    let textTask: TextLayer | undefined;
    const layer = textLayer.current;
    const timer = window.setTimeout(() => {
      render = page.render({ canvas, viewport, transform: [ratio, 0, 0, ratio, 0, 0] });
      void render.promise.then(() => {
        if (!active) return;
        host.replaceChildren(canvas);
        setFailed(false);
      }).catch(() => {
        if (active) setFailed(true);
      });
      if (layer) {
        layer.replaceChildren();
        layer.style.setProperty('--total-scale-factor', String(viewport.scale));
        layer.style.setProperty('--scale-round-x', '1px');
        layer.style.setProperty('--scale-round-y', '1px');
        void page.getTextContent().then(content => {
          if (!active || !layer) return;
          textTask = new TextLayer({ textContentSource: content, container: layer, viewport });
          return textTask.render();
        }).catch(() => {});
      }
    }, 80);
    return () => {
      active = false;
      window.clearTimeout(timer);
      render?.cancel();
      textTask?.cancel();
    };
  }, [nearViewport, naturalWidth, page, width]);

  return (
    <div ref={frame} data-pdf-page={pageNumber} aria-label={`PDF 第 ${pageNumber} 页`}
      role="group" className="relative mx-auto bg-white shadow-sm"
      style={{ width, aspectRatio: natural ? natural.width / natural.height : ratio }}
      onMouseUp={finishTextSelection}>
      <div ref={surface} className="peer absolute inset-0" />
      {!failed && <div className="absolute inset-0 hidden items-center justify-center text-xs text-slate-500 peer-empty:flex">
        正在绘制第 {pageNumber} 页…
      </div>}
      <div ref={textLayer} className="textLayer" />
      {failed && <p role="status" className="p-3 text-slate-900">这一页暂时无法渲染。</p>}
      {rects.length > 0 && (
        <div className="pointer-events-none absolute inset-0 peer-empty:hidden" aria-label="原文证据高亮">
          {rects.map(([left, top, right, bottom], index) => (
            <div key={index} className={bottom - top > .065 ? 'absolute' : 'absolute bg-yellow-300/55'} style={{
              boxShadow: bottom - top > .065 ? 'inset 0 0 0 2px #2563eb' : undefined,
              left: `${left * 100}%`, top: `${top * 100}%`,
              width: `${(right - left) * 100}%`, height: `${(bottom - top) * 100}%`,
            }} />
          ))}
        </div>
      )}
      {annotations.map(annotation => (
        <Fragment key={annotation.id}>
          {annotation.rects.map((rect, index) => {
            const [x0, y0, x1, y1] = rect;
            const box = {
              left: `${x0 * 100}%`, top: `${y0 * 100}%`,
              width: `${(x1 - x0) * 100}%`, height: `${(y1 - y0) * 100}%`,
            };
            const style = annotation.kind === 'underline'
              ? { ...box, borderBottom: `3px solid ${annotation.color}` }
              : { ...box, backgroundColor: annotation.color, opacity: 0.35 };
            return (
              <div
                key={index}
                data-annotation-id={annotation.id}
                className={`pointer-events-none absolute ${annotation.kind === 'underline' ? '' : 'rounded-sm'}`}
                style={style}
              />
            );
          })}
        </Fragment>
      ))}
    </div>
  );
}

// Pages have a fixed pixel width until the next React commit. Remember the
// point in the old layout even if dragging has already resized the container.
function readingPoint(scroller: HTMLDivElement, width: number, height: number, pointer?: WheelEvent) {
  const viewport = scroller.getBoundingClientRect();
  const x = pointer?.clientX ?? viewport.left + width / 2;
  const y = pointer?.clientY ?? viewport.top + height / 2;
  const pages = scroller.firstElementChild?.children;
  if (!pages?.length) return null;
  // Use the page below a gap, including when the pointer is over a margin.
  let low = 0, high = pages.length - 1;
  while (low < high) {
    const mid = Math.floor((low + high) / 2);
    if (pages[mid].getBoundingClientRect().bottom < y) low = mid + 1;
    else high = mid;
  }
  const page = pages[low];
  const rect = page.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  return {
    page, x: (x - rect.left) / rect.width, y: (y - rect.top) / rect.height,
    clientX: pointer?.clientX, clientY: pointer?.clientY,
  };
}

export default function PdfReferencePreview({
  url, sources, onError, onNavigation, onPageChange, pageJump, selectionId, focusedCitation,
  annotations = [], onCreateAnnotation,
}: PdfReferencePreviewProps) {
  const [annotationMode, setAnnotationMode] = useState<AnnotationKind | null>(null);
  const [preview, setPreview] = useState<{ pdf: PDFDocumentProxy; initialPage: PDFPageProxy } | null>(null);
  const [pages, setPages] = useState(new Map<number, PDFPageProxy>());
  const focusedPage = focusedCitation === undefined ? undefined
    : sources.find(source => source.citation_number === focusedCitation)?.page_index;
  const preferredPage = useRef(focusedPage === undefined
    ? Math.min(...sources.map(source => (source.page_index ?? Infinity) + 1)) : focusedPage + 1);
  const pdf = preview?.pdf;
  const totalPages = pdf?.numPages ?? 0;
  const requestPage = useCallback(async (pageNumber: number) => {
    if (!pdf) throw new Error('PDF is not ready');
    const page = await pdf.getPage(pageNumber);
    setPages(current => current.has(pageNumber) ? current : new Map(current).set(pageNumber, page));
    return page;
  }, [pdf]);
  const [scroller, setScroller] = useState<HTMLDivElement | null>(null);
  useEffect(() => {
    if (!scroller || !onPageChange || !totalPages) return;
    let frame = 0;
    const sync = () => {
      frame = 0;
      const point = readingPoint(scroller, scroller.clientWidth, scroller.clientHeight);
      if (point) onPageChange(Number(point.page.getAttribute('data-pdf-page')) - 1);
    };
    const schedule = () => { if (!frame) frame = requestAnimationFrame(sync); };
    schedule();
    scroller.addEventListener('scroll', schedule, { passive: true });
    return () => { cancelAnimationFrame(frame); scroller.removeEventListener('scroll', schedule); };
  }, [scroller, onPageChange, totalPages]);
  const [availableWidth, setAvailableWidth] = useState(0);
  const [viewportHeight, setViewportHeight] = useState(0);
  const [zoom, setZoom] = useState(1);
  const anchor = useRef<ReturnType<typeof readingPoint>>(null);
  const [selected, setSelected] = useState<{ selectionId?: number; index: number }>();
  const highlights = new Map<number, PageRect[]>();
  for (const source of sources) {
    const index = source.page_index;
    if (index === undefined || !Number.isInteger(index) || index < 0 || index >= totalPages) continue;
    const rects = highlights.get(index) ?? [];
    rects.push(...(source.rects ?? []));
    highlights.set(index, rects);
  }
  const annotationsByPage = new Map<number, PdfAnnotation[]>();
  for (const annotation of annotations) {
    if (annotation.kind === 'note') continue;
    const current = annotationsByPage.get(annotation.page_index) ?? [];
    current.push(annotation);
    annotationsByPage.set(annotation.page_index, current);
  }
  const createFromSelection = async (kind: AnnotationKind, { pageIndex, rects, quote }: AnnotationSelection) => {
    if (!onCreateAnnotation) return;
    try {
      await onCreateAnnotation({
        page_index: pageIndex,
        kind,
        color: kind === 'highlight' ? '#facc15' : '#2563eb',
        rects,
        quote,
        note: '',
      });
    } catch {
      // The parent shows the error message.
    }
  };
  const handleSelection = (selection: AnnotationSelection) => {
    if (!annotationMode) return;
    void createFromSelection(annotationMode, selection);
  };
  const applyCurrentSelection = (kind: AnnotationKind) => {
    const selection = window.getSelection();
    if (!selection || selection.isCollapsed || selection.rangeCount === 0) return;
    const range = selection.getRangeAt(0);
    const node = range.startContainer.nodeType === Node.ELEMENT_NODE
      ? range.startContainer as Element
      : range.startContainer.parentElement;
    const page = node?.closest<HTMLElement>('[data-pdf-page]');
    if (!page) return;
    const pageRect = page.getBoundingClientRect();
    if (!pageRect.width || !pageRect.height) return;
    const rects = selectionRects(range, pageRect);
    if (!rects.length) return;
    const quote = selection.toString().trim().replace(/\s+/g, ' ').slice(0, 2000);
    const pageIndex = Number(page.dataset.pdfPage) - 1;
    selection.removeAllRanges();
    void createFromSelection(kind, { pageIndex, rects, quote });
  };
  const evidence = sources.flatMap((source, index) => {
    const pageIndex = source.page_index;
    const rects = source.rects ?? [];
    const top = rects.length ? Math.min(...rects.map(rect => rect[1])) : 0;
    const bottom = rects.length ? Math.max(...rects.map(rect => rect[3])) : 1;
    const centerX = rects.length
      ? (Math.min(...rects.map(rect => rect[0])) + Math.max(...rects.map(rect => rect[2]))) / 2
      : 0.5;
    return pageIndex !== undefined && highlights.has(pageIndex) ? [{
      index, pageIndex, top, centerY: (top + bottom) / 2, centerX,
      number: source.citation_number,
      precision: !source.rects?.length ? '仅页码' : source.citation_precision === 'fragment' ? '片段高亮' : '原文高亮',
    }] : [];
  }).sort((a, b) => a.pageIndex - b.pageIndex || a.top - b.top);
  const localSelection = selected && selected.selectionId === selectionId ? selected : undefined;
  const target = (localSelection && evidence.find(item => item.index === localSelection.index))
    || (focusedCitation !== undefined && evidence.find(item => item.number === focusedCitation)) || evidence[0];
  const firstEvidencePage = target?.pageIndex;
  const firstEvidenceCenterY = target?.centerY ?? 0.5;
  const firstEvidenceCenterX = target?.centerX ?? 0.5;
  const initialButton = useRef<HTMLButtonElement>(null);
  const canRead = preview !== null && availableWidth > 0;
  const initialViewport = preview?.initialPage.getViewport({ scale: 1 });
  const initialRatio = initialViewport ? initialViewport.width / initialViewport.height : 1;
  const firstEvidencePageReady = firstEvidencePage !== undefined && pages.has(firstEvidencePage + 1);

  useEffect(() => {
    let active = true;
    const task = getDocument({
      url,
      useWorkerFetch: false,
      CMapReaderFactory: CMapReader,
      StandardFontDataFactory: StandardFontReader,
    });
    void task.promise.then(async pdf => {
      if (!active) return;
      const wanted = preferredPage.current;
      const initialPage = await pdf.getPage(Number.isInteger(wanted) && wanted > 0 && wanted <= pdf.numPages ? wanted : 1);
      if (!active) return;
      setPages(new Map([[initialPage.pageNumber, initialPage]]));
      setPreview({ pdf, initialPage });
      if (onNavigation) {
        onNavigation({ totalPages: pdf.numPages, bookmarks: [] });
        void readBookmarks(pdf).catch(() => []).then(bookmarks => {
          if (active) onNavigation({ totalPages: pdf.numPages, bookmarks });
        });
      }
    }).catch(() => { if (active) onError(); });
    return () => {
      active = false;
      void task.destroy().catch(() => {});
    };
  }, [url, onError, onNavigation]);

  useLayoutEffect(() => {
    if (!scroller) return;
    let width = 0, height = 0;
    const measure = () => {
      if (width === scroller.clientWidth && height === scroller.clientHeight) return;
      if (width && height) anchor.current ??= readingPoint(scroller, width, height);
      width = scroller.clientWidth;
      height = scroller.clientHeight;
      setAvailableWidth(Math.max(0, width - 16));
      setViewportHeight(height);
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(scroller);
    return () => observer.disconnect();
  }, [scroller]);

  useLayoutEffect(() => {
    const point = anchor.current;
    anchor.current = null;
    if (!scroller || !point || !scroller.contains(point.page)) return;
    const viewport = scroller.getBoundingClientRect();
    const rect = point.page.getBoundingClientRect();
    const x = point.clientX ?? viewport.left + scroller.clientWidth / 2;
    const y = point.clientY ?? viewport.top + scroller.clientHeight / 2;
    scroller.scrollBy(rect.left + point.x * rect.width - x, rect.top + point.y * rect.height - y);
  }, [scroller, zoom, availableWidth, viewportHeight]);

  useLayoutEffect(() => {
    if (!scroller || !canRead || firstEvidencePage === undefined) return;
    const button = initialButton.current;
    const list = button?.parentElement;
    if (list && button) {
      list.scrollTop += button.getBoundingClientRect().top - list.getBoundingClientRect().top
        + (button.offsetHeight - list.clientHeight) / 2;
    }
    jumpToEvidence(scroller, firstEvidencePage, firstEvidenceCenterY, firstEvidenceCenterX);
  }, [scroller, canRead, selectionId, localSelection, firstEvidencePage, firstEvidencePageReady, firstEvidenceCenterY, firstEvidenceCenterX]);

  useEffect(() => {
    if (!scroller || !canRead || !pageJump) return;
    if (pageJump.pageIndex < 0 || pageJump.pageIndex >= totalPages) return;
    if (!pageJump.title) {
      scrollToPdfPosition(scroller, pageJump.pageIndex, 0, 8);
      return;
    }
    let active = true;
    const title = pageJump.title;
    // Bring the target into view while its page dimensions and heading load.
    scrollToPdfPosition(scroller, pageJump.pageIndex, 0, 8);
    void Promise.resolve().then(() => requestPage(pageJump.pageIndex + 1)).then(async page => {
      const viewport = page.getViewport({ scale: 1 });
      const { x, y } = pageJump.destination ?? {};
      const hasDestinationY = page.rotate % 180 === 0 ? y !== undefined : x !== undefined;
      const destinationY = hasDestinationY
        ? viewport.convertToViewportPoint(x ?? page.view[0], y ?? page.view[3])[1] / viewport.height
        : undefined;
      return await findHeading(page, title, destinationY).catch(() => undefined) ?? destinationY;
    }).catch(() => undefined).then(top => {
      if (!active) return;
      if (top === undefined) {
        scrollToPdfPosition(scroller, pageJump.pageIndex, 0, 8);
      } else {
        scrollToPdfPosition(scroller, pageJump.pageIndex, Math.max(0, Math.min(1, top)), scroller.clientHeight / 2);
      }
    });
    return () => { active = false; };
  }, [canRead, pageJump, totalPages, requestPage, scroller]);

  const changeZoom = useCallback((factor: number | null, pointer?: WheelEvent) => {
    const next = factor === null ? 1 : Math.min(3, Math.max(0.5, zoom * factor));
    if (zoom === next) return;
    if (scroller) anchor.current = readingPoint(scroller, scroller.clientWidth, scroller.clientHeight, pointer);
    setZoom(next);
  }, [scroller, zoom]);

  useEffect(() => {
    if (!scroller) return;
    const handleWheel = (event: WheelEvent) => {
      if (!event.ctrlKey || event.deltaY === 0) return;
      event.preventDefault();
      changeZoom(event.deltaY < 0 ? 1.1 : 1 / 1.1, event);
    };
    scroller.addEventListener('wheel', handleWheel, { passive: false });
    return () => scroller.removeEventListener('wheel', handleWheel);
  }, [scroller, changeZoom]);

  return (
    <div className="flex h-full min-h-0 min-w-0 flex-col gap-2 text-sm">
      <div className="flex shrink-0 flex-wrap items-center gap-2 text-xs text-slate-600 dark:text-slate-300">
        <span className="mr-auto tabular-nums">{totalPages ? `共 ${totalPages} 页` : 'PDF'}</span>
        <div className="flex items-center rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
          <button type="button" aria-label="缩小 PDF" className={zoomButton}
            disabled={zoom <= 0.5} onClick={() => changeZoom(1 / 1.1)}>−</button>
          <button type="button" className="h-7 w-12 rounded-md tabular-nums hover:bg-white dark:hover:bg-slate-700"
            aria-label="恢复适合宽度" onClick={() => changeZoom(null)}>{Math.round(zoom * 100)}%</button>
          <button type="button" aria-label="放大 PDF" className={zoomButton}
            disabled={zoom >= 3} onClick={() => changeZoom(1.1)}>+</button>
        </div>
        {onCreateAnnotation && (
          <div role="group" aria-label="标注工具" className="flex items-center gap-0.5 rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
            {(['highlight', 'underline'] as const).map(kind => (
              <button key={kind} type="button" aria-pressed={annotationMode === kind}
                className="flex h-7 items-center gap-1 rounded-md px-2 transition-colors hover:bg-white aria-pressed:bg-white aria-pressed:text-brand-700 aria-pressed:shadow-sm dark:hover:bg-slate-700 dark:aria-pressed:bg-slate-600 dark:aria-pressed:text-white"
                onMouseDown={event => event.preventDefault()}
                onClick={() => {
                  const next = annotationMode === kind ? null : kind;
                  setAnnotationMode(next);
                  if (next) applyCurrentSelection(next);
                }}>
                <svg aria-hidden="true" width="15" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
                  {kind === 'highlight' ? <path d="m3 9 7-7 4 4-7 7-4-4Zm1 1-2 3h4" /> : <path d="M4 2v5a4 4 0 0 0 8 0V2" />}
                  <path d="M2 14.5h12" stroke={kind === 'highlight' ? '#eab308' : '#3b82f6'} strokeWidth="2" />
                </svg>
                {kind === 'highlight' ? '高亮' : '下划线'}
              </button>
            ))}
          </div>
        )}
        <a href={url} target="_blank" rel="noopener noreferrer" title="打开原文件" aria-label="打开原文件"
          className="rounded-md p-2 hover:bg-slate-100 hover:text-brand-600 dark:hover:bg-slate-700">
          <svg aria-hidden="true" width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
            <path d="M9 2h5v5M14 2 7 9M6 3H2v11h11v-4" />
          </svg>
        </a>
        {evidence.length > 0 && (
          <div className={evidence.length === 1 ? 'flex' : 'flex max-h-16 w-full flex-wrap gap-1 overflow-auto'} aria-label="引用片段">
            {evidence.map(({ index, pageIndex, number, precision }) => (
              <button key={index} type="button" ref={index === target?.index ? initialButton : undefined}
                title={`片段 ${index + 1} · 第 ${pageIndex + 1} 页 · ${precision}`}
                aria-pressed={index === target?.index}
                onClick={() => setSelected({ selectionId, index })}
                className="rounded-md bg-slate-100 px-2 py-1 text-xs hover:underline aria-pressed:bg-amber-100 aria-pressed:text-amber-900 dark:bg-slate-800 dark:aria-pressed:bg-amber-900/50 dark:aria-pressed:text-amber-200">
                {evidence.length > 1 && `[${number ?? index + 1}] `}第 {pageIndex + 1} 页
              </button>
            ))}
          </div>
        )}
      </div>
      <div ref={setScroller} tabIndex={0} aria-label="PDF 全文页面"
        className="min-h-0 flex-1 overflow-auto overscroll-contain [overflow-anchor:none] rounded bg-slate-200 dark:bg-slate-800">
        {!canRead && <p role="status" className="p-3">正在加载 PDF 全文…</p>}
        {canRead && <div className="space-y-2 px-2" style={{
          width: Math.max(availableWidth, availableWidth * zoom) + 16,
        }}>
          {Array.from({ length: totalPages }, (_, index) => (
            <PdfPage key={index + 1} page={pages.get(index + 1)} pageNumber={index + 1}
              ratio={initialRatio} requestPage={requestPage} scroller={scroller}
              width={availableWidth * zoom} rects={highlights.get(index) ?? emptyRects}
              annotations={annotationsByPage.get(index) ?? []}
              annotationMode={annotationMode}
              onSelect={onCreateAnnotation ? handleSelection : undefined} />
          ))}
        </div>}
      </div>
    </div>
  );
}

function normalizeHeading(title: string) {
  return title.normalize('NFKC').toLowerCase().trim()
    .replace(/^\d+(?:\.\d+)*[.)]?\s+/u, '')
    .replace(/[^\p{L}\p{N}\p{M}]/gu, '');
}

async function findHeading(page: PDFPageProxy, title: string, destinationY?: number) {
  const normalizedTitle = normalizeHeading(title);
  if (!normalizedTitle) return undefined;
  const viewport = page.getViewport({ scale: 1 });
  const { items } = await page.getTextContent();
  const lines: { text: string; y: number; height: number }[] = [];
  let line: (typeof lines)[number] | undefined;
  for (const item of items) {
    if (!('str' in item)) continue;
    if (item.str.trim()) {
      const [, y] = viewport.convertToViewportPoint(item.transform[4], item.transform[5]);
      if (!line || Math.abs(line.y - y) > Math.max(2, item.height * 0.35)) {
        line = { text: '', y, height: item.height };
        lines.push(line);
      }
      line.text += (line.text ? ' ' : '') + item.str;
      line.height = Math.max(line.height, item.height);
    }
    if (item.hasEOL) line = undefined;
  }
  const matches = lines.filter(candidate => normalizeHeading(candidate.text) === normalizedTitle);
  const position = (candidate: (typeof lines)[number]) => (candidate.y - candidate.height / 2) / viewport.height;
  matches.sort((a, b) => destinationY === undefined ? b.height - a.height
    : Math.abs(position(a) - destinationY) - Math.abs(position(b) - destinationY));
  return matches[0] ? position(matches[0]) : undefined;
}

function jumpToEvidence(scroller: HTMLDivElement | null, pageIndex: number, y: number, x: number) {
  if (!scroller) return;
  scrollToPdfPosition(scroller, pageIndex, y, scroller.clientHeight / 2, x);
}

function scrollToPdfPosition(scroller: HTMLDivElement, pageIndex: number, top: number, offset: number, x?: number) {
  const element = scroller.querySelector(`[data-pdf-page="${pageIndex + 1}"]`);
  if (!element) return;
  const rect = element.getBoundingClientRect();
  const viewport = scroller.getBoundingClientRect();
  scroller.scrollTop += rect.top + rect.height * top - viewport.top - offset;
  if (x !== undefined) {
    scroller.scrollLeft += rect.left + rect.width * x - viewport.left - scroller.clientWidth / 2;
  }
}
