import { useRef, useState } from 'react';
import { Icon } from '@iconify/react';
import type { PdfAnnotation } from '../services/api';

interface AnnotationCardProps {
  annotation: PdfAnnotation;
  onLocate: () => void;
  onEdit: (note: string) => void;
  onSaveNote: () => void;
  onRemove: () => void;
}

export function AnnotationCard({ annotation, onLocate, onEdit, onSaveNote, onRemove }: AnnotationCardProps) {
  const cancelled = useRef(false);
  const [draft, setDraft] = useState<string | null>(null);
  const page = annotation.page_index + 1;
  const type = annotation.kind === 'highlight' ? '高亮' : '下划线';
  return (
    <article data-annotation-id={annotation.id}
      className="rounded-xl border border-slate-200 bg-white p-3 text-xs dark:border-slate-700 dark:bg-slate-800">
      <button type="button" title={annotation.quote || '定位原文'} aria-label={`定位第 ${page} 页原文`}
        onClick={onLocate} style={{ borderLeftColor: annotation.color }}
        className="block w-full rounded-md border-l-[3px] bg-slate-50 px-3 py-2.5 text-left text-[13px] leading-relaxed text-slate-600 hover:bg-slate-100 dark:bg-slate-900/70 dark:text-slate-300 dark:hover:bg-slate-900">
        <span className="line-clamp-5 whitespace-pre-line break-words [overflow-wrap:anywhere]">
          {annotation.quote || '查看原文标注'}
        </span>
      </button>
      <label className="mt-2 flex cursor-text items-start gap-1.5 rounded-md px-1.5 py-1 text-slate-400 transition-colors hover:bg-slate-50 focus-within:bg-brand-50/60 focus-within:ring-1 focus-within:ring-brand-200 dark:hover:bg-slate-700 dark:focus-within:bg-slate-700 dark:focus-within:ring-brand-700">
        <Icon icon="solar:pen-linear" className="mt-1 shrink-0 text-sm" />
        <textarea rows={1} aria-label={`第 ${page} 页批注`} placeholder="添加批注…" maxLength={5000}
          className="max-h-52 min-h-5 min-w-0 flex-1 resize-none bg-transparent text-sm leading-relaxed text-slate-800 outline-none placeholder:text-xs placeholder:text-slate-400 dark:text-slate-100 [field-sizing:content]"
          value={draft ?? annotation.note}
          onChange={event => setDraft(event.target.value)}
          onBlur={() => {
            if (!cancelled.current && draft !== null && draft.trim() !== annotation.note) onEdit(draft.trim());
            cancelled.current = false;
            setDraft(null);
          }}
          onKeyDown={event => {
            if (event.nativeEvent.isComposing) return;
            if (event.key === 'Escape') {
              event.preventDefault();
              event.stopPropagation();
              cancelled.current = true;
              event.currentTarget.blur();
            } else if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
              event.preventDefault();
              event.currentTarget.blur();
            }
          }} />
      </label>
      <footer className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1 border-t border-slate-100 pt-2 text-slate-500 dark:border-slate-700 dark:text-slate-400">
        <button type="button" onClick={onLocate} title={type + ' · 跳转至原文'}
          className="mr-auto flex items-center gap-1 rounded px-1 py-1 hover:text-brand-600 dark:hover:text-brand-300">
          <Icon icon="solar:document-text-linear" className="text-sm" />第 {page} 页
        </button>
        <button type="button" onClick={onSaveNote}
          className="flex items-center gap-1 rounded px-1 py-1 hover:bg-brand-50 hover:text-brand-600 dark:hover:bg-slate-700 dark:hover:text-brand-300">
          <Icon icon="solar:notebook-linear" className="text-sm" />存入科研笔记
        </button>
        <button type="button" onClick={onRemove} title="删除标注" aria-label="删除标注"
          className="rounded p-1 text-sm text-slate-400 hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-900/20">
          <Icon icon="solar:trash-bin-trash-linear" />
        </button>
      </footer>
    </article>
  );
}
