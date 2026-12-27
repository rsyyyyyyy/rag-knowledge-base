import { UnderlinePicker } from './UnderlinePicker';
import { AnnotationHover } from './AnnotationHover';
import { annotationHitTest } from './annotationHitTest';
import { useEffect, useMemo, useRef, useState } from 'react';
import { message } from 'antd';
import type { AnnotationDraft, AnnotationKind, PdfAnnotation } from '../services/api';

type Picked = Pick<AnnotationDraft, 'page_index' | 'quote' | 'rects'>;
type Popup = { pick: Picked; x: number; y: number; existing?: PdfAnnotation };
const colors = [['黄色', '#facc15'], ['绿色', '#4ade80'], ['蓝色', '#60a5fa'], ['粉色', '#f472b6']];
const tool = 'h-7 rounded-md px-1.5 text-xs hover:bg-slate-100 dark:hover:bg-slate-700';

export function AnnotationTools({ scroller, annotations, mode, setMode, create, update, remove, underlineColor, onUnderlineColor }: {
  scroller: HTMLDivElement; annotations: PdfAnnotation[]; mode: AnnotationKind | null;
  setMode: (kind: AnnotationKind | null) => void;
  underlineColor: string; onUnderlineColor: (color: string) => void;
  create: (draft: AnnotationDraft) => void;
  update?: (id: string, draft: AnnotationDraft) => void;
  remove?: (id: string) => void;
}) {
  const hitTest = useMemo(() => annotationHitTest(annotations), [annotations]);
  const [popup, show] = useState<Popup | null>(null);
  const [editing, edit] = useState(false);
  const [note, setNote] = useState('');
  const bar = useRef<HTMLDivElement>(null);
  function close() {
    show(null);
    edit(false);
    window.getSelection()?.removeAllRanges();
  }
  function save({ pick, existing }: Popup, kind: AnnotationKind, color: string, text = existing?.note ?? '') {
    const { page_index, quote, rects } = pick;
    const draft = { page_index, quote, rects, note: text, kind, color };
    if (existing) update?.(existing.id, draft);
    else create(draft);
    close();
  }
  function mark(target: Popup, kind: AnnotationKind) {
    save(target, kind, kind === 'underline' ? underlineColor : '#facc15');
  }
  function saveNote() {
    if (!popup || (!note.trim() && !popup.existing)) return;
    save(popup, popup.existing?.kind ?? 'highlight', popup.existing?.color ?? '#facc15', note.trim());
  }
  function selected(): Popup | null {
    const selection = window.getSelection();
    if (!selection?.rangeCount || selection.isCollapsed) return null;
    const range = selection.getRangeAt(0);
    const page = range.startContainer.parentElement?.closest<HTMLElement>('[data-pdf-page]');
    if (!page || !scroller.contains(page)) return null;
    if (!page.contains(range.endContainer)) {
      message.info('请在同一页内选择标注文字。');
      return null;
    }
    const bounds = page.getBoundingClientRect();
    const rects = selectionRects(range, bounds);
    const quote = selection.toString().trim().replace(/\s+/g, ' ');
    if (!rects.length || !quote) return null;
    if (rects.length > 100 || quote.length > 2000) {
      message.info('选区过长，请分段标注。');
      return null;
    }
    const first = rects[0];
    return { pick: { page_index: Number(page.dataset.pdfPage) - 1, rects, quote },
      x: bounds.left + bounds.width * (first[0] + first[2]) / 2, y: bounds.top + bounds.height * first[1] };
  }

  const previousMode = useRef(mode);
  useEffect(() => {
    if (mode && mode !== previousMode.current && popup && !popup.existing) mark(popup, mode);
    previousMode.current = mode;
  });
  useEffect(() => {
    function release(event: MouseEvent) {
      if (event.button !== 0) return;
      const target = selected();
      if (target) {
        if (mode) mark(target, mode);
        else { show(target); setNote(''); edit(false); }
        return;
      }
      if (!window.getSelection()?.isCollapsed) return;
      const existing = hitTest(event)?.annotation;
      if (existing) {
        show({ pick: existing, existing, x: event.clientX, y: event.clientY });
        setNote(existing.note);
        edit(false);
      }
    }
    function keydown(e: KeyboardEvent) {
      if (e.isComposing || e.repeat || e.defaultPrevented) return;
      if (e.key === 'Escape' && (popup || mode)) {
        e.preventDefault(); close(); setMode(null); return;
      }
      if ((e.target as HTMLElement)?.closest?.('input,textarea,select,[contenteditable=true]')) return;
      if (e.ctrlKey || e.metaKey || e.altKey || editing) return;
      const key = e.key.toLowerCase();
      if (!['h','u','n'].includes(key)) return;
      const target = popup ?? selected();
      if (!target) return;
      e.preventDefault();
      if (key === 'n') { show(target); edit(true); }
      else mark(target, key === 'h' ? 'highlight' : 'underline');
    }
    function outside(e: PointerEvent) {
      if (!bar.current || bar.current.contains(e.target as Node)) return;
      if ((e.target as Element).closest('[aria-label="标注工具"]')) return;
      show(null); edit(false);
    }
    function dismiss() { if (!editing) show(null); }
    scroller.addEventListener('mouseup', release);
    scroller.addEventListener('scroll', dismiss);
    window.addEventListener('resize', dismiss);
    document.addEventListener('keydown', keydown);
    document.addEventListener('pointerdown', outside);
    return () => {
      scroller.removeEventListener('mouseup', release);
      scroller.removeEventListener('scroll', dismiss);
      window.removeEventListener('resize', dismiss);
      document.removeEventListener('keydown', keydown);
      document.removeEventListener('pointerdown', outside);
    };
  });

  useEffect(() => {
    if (popup?.existing && !annotations.some(a => a.id === popup.existing?.id)) show(null);
  }, [annotations, popup]);

  if (!popup) return <AnnotationHover scroller={scroller} hitTest={hitTest} />;
  const { existing, x, y } = popup;
  const width = Math.min(editing ? 294 : existing ? 292 : 252, window.innerWidth - 16);
  const height = editing ? 152 : 42;
  return <div ref={bar} role="group" aria-label="划词标注"
    className="fixed z-[1200] rounded-xl border border-slate-200 bg-white p-1.5 text-slate-700 shadow-lg dark:border-slate-600 dark:bg-slate-900 dark:text-white"
    style={{ width, left: Math.max(8, Math.min(x - width / 2, window.innerWidth - width - 8)),
      top: Math.max(8, Math.min(y > height + 10 ? y - height - 8 : y + 26, window.innerHeight - height - 8)) }}
    onMouseDown={e => { if (!editing) e.preventDefault(); }}>
    {editing ? <>
      <textarea autoFocus aria-label="批注内容" maxLength={5000} placeholder="写下想法…" value={note}
        onKeyDown={e => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') saveNote(); }}
        onChange={e => setNote(e.target.value)}
        className="block h-24 w-full resize-none rounded-md bg-transparent p-2 text-sm outline-none" />
      <div className="flex justify-end gap-2">
        <button className={tool} onClick={close}>取消</button>
        <button disabled={!existing && !note.trim()} className="rounded-md bg-brand-600 px-3 text-xs text-white disabled:opacity-50" onClick={saveNote}>保存批注</button>
      </div>
    </> : <div className="flex items-center justify-between">
      {colors.map(([name,color]) => <button key={color} aria-label={name + '高亮'} title={name + '高亮' + (name === '黄色' ? ' (H)' : '')}
        className="grid size-6 place-items-center rounded-full hover:bg-slate-100 dark:hover:bg-slate-700"
        onClick={() => save(popup, 'highlight', color)}>
        <span className="size-4 rounded-full" style={{ backgroundColor: color, outline: existing?.kind === 'highlight' && existing.color === color ? '1px solid currentColor' : undefined, outlineOffset: 2 }} />
      </button>)}
      <UnderlinePicker color={existing?.kind === 'underline' ? existing.color : underlineColor} below={y < 110}
        onPick={color => {
          onUnderlineColor(color);
          save(popup, 'underline', color);
        }}>
        <button type="button" className={tool + ' font-semibold underline decoration-2 underline-offset-2'}
          style={{ textDecorationColor: underlineColor }} title="下划线 (U)" aria-label="添加下划线"
          onClick={() => mark(popup, 'underline')}>U</button>
      </UnderlinePicker>
      <button className={tool} title={existing?.note || '添加批注 (N)'} onClick={() => edit(true)}>{existing?.note ? '编辑' : '批注'}</button>
      <button className={tool} onClick={async () => {
        try { await navigator.clipboard.writeText(popup.pick.quote); close(); }
        catch { message.error('复制失败，请使用系统复制快捷键。'); }
      }}>复制</button>
      {existing && <button className={tool + ' text-red-500'} onClick={() => { remove?.(existing.id); close(); }}>删除</button>}
    </div>}
  </div>;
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
