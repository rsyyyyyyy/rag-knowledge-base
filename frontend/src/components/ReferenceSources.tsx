import { Icon } from '@iconify/react';
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import { getCitedSources, getDocumentFileUrl, getDocumentView, getSourcePdfVersion, type Source } from '../services/api';

const PdfReferencePreview = lazy(() => import('./PdfReferencePreview'));

export interface ReferenceFile {
  versionId?: string;
  selectionId?: number;
  focusedCitation?: number;
  pageJump?: { pageIndex: number };
  id: string;
  filename: string;
  sources: Source[];
}

interface TextRange {
  start: number;
  end: number;
}

function locateEvidence(text: string, sources: Source[]) {
  const ranges: TextRange[] = [];
  const unmatched: Source[] = [];

  for (const source of sources) {
    const excerpt = source.excerpt.trim();
    if (!excerpt) continue;

    // Long saved excerpts can exceed the browser's regexp size limit.
    if (!text || excerpt.length > 4096) {
      const start = text.indexOf(excerpt);
      if (start < 0) unmatched.push(source);
      else ranges.push({ start, end: start + excerpt.length });
      continue;
    }
    // Indexing can collapse paragraph breaks. Match equivalent whitespace in the original.
    const pattern = excerpt
      .split(/\s+/)
      .map(word => word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
      .join('\\s+');
    const matches = [...text.matchAll(new RegExp(pattern, 'g'))];
    if (!matches.length) unmatched.push(source);

    for (const match of matches) {
      ranges.push({ start: match.index, end: match.index + match[0].length });
    }
  }

  const merged: TextRange[] = [];
  for (const range of ranges.sort((a, b) => a.start - b.start || a.end - b.end)) {
    const previous = merged[merged.length - 1];
    if (previous && range.start < previous.end) {
      previous.end = Math.max(previous.end, range.end);
    } else {
      merged.push(range);
    }
  }
  return { ranges: merged, unmatched };
}

function AttachmentPreview({ sources }: { sources: Source[] }) {
  return <>
    {sources.map((source, index) => (
      <article key={index} className="mb-4 space-y-2 text-sm">
        <p className="text-xs text-gray-500 dark:text-slate-400">
          {source.attachmentBasis === 'abstract' ? '论文摘要'
            : source.attachmentBasis === 'pdf' ? '本轮提供给模型的 PDF 提取文本' : '本轮提供给模型的附件文本'}
        </p>
        {source.sourceUrl && (
          <a href={source.sourceUrl} target="_blank" rel="noopener noreferrer" className="inline-block text-brand-600 underline">
            打开论文来源
          </a>
        )}
        <p className="whitespace-pre-wrap break-words leading-relaxed">{source.excerpt || '暂无可显示的附件文本。'}</p>
      </article>
    ))}
  </>;
}

function SavedExcerpts({ sources }: { sources: Source[] }) {
  return sources.map((source, index) => (
    <div key={index} className="mt-3 space-y-1">
      {source.page_index != null && <p className="text-xs text-gray-500 dark:text-slate-400">
        {source.citation_number && '[' + source.citation_number + '] '}第 {source.page_index + 1} 页
      </p>}
      <p className="whitespace-pre-wrap break-words text-sm">
        <mark className="bg-yellow-200 text-slate-950">{source.excerpt}</mark>
      </p>
    </div>
  ));
}

function TextPreview({ file }: { file: ReferenceFile }) {
  const [text, setText] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const firstHighlight = useRef<HTMLElement>(null);
  const { ranges, unmatched } = useMemo(() => locateEvidence(text, file.sources), [text, file.sources]);

  useEffect(() => {
    let active = true;
    getDocumentView(file.id).then(view => {
      if (!active) return;
      if (view.content) setText(view.content);
      else setError('原文件没有可用于定位的文本。');
    }).catch(() => {
      if (active) setError('原文件暂时无法预览。');
    }).finally(() => {
      if (active) setLoading(false);
    });
    return () => { active = false; };
  }, [file.id]);

  useEffect(() => {
    if (!loading && ranges.length) {
      firstHighlight.current?.scrollIntoView({ block: 'center' });
    }
  }, [loading, ranges, file.selectionId]);

  if (loading) return <p role="status">正在加载原文…</p>;

  const highlightStyle = 'bg-yellow-200 text-slate-950';
  return (
    <>
      {!error && <a
        className="mb-4 inline-block text-brand-600 underline"
        href={getDocumentFileUrl(file.id)}
        target="_blank"
        rel="noopener noreferrer"
      >
        打开原文件
      </a>}
      {!!text && (
        <div className="whitespace-pre-wrap break-words text-sm leading-relaxed">
          {ranges.map((range, index) => (
            <span key={range.start}>
              {text.slice(index ? ranges[index - 1].end : 0, range.start)}
              <mark ref={index === 0 ? firstHighlight : undefined} className={highlightStyle}>
                {text.slice(range.start, range.end)}
              </mark>
            </span>
          ))}
          {text.slice(ranges[ranges.length - 1]?.end ?? 0)}
        </div>
      )}
      {!!unmatched.length && (
        <div className="mt-4 space-y-2 border-t border-gray-200 pt-4">
          <p className="text-sm">{error || '部分片段未在当前原文中定位。'}以下是检索时保存的片段。</p>
          <SavedExcerpts sources={unmatched} />
        </div>
      )}
    </>
  );
}

function PdfUnavailable({ file, url, onRetry, onLocal }: {
  file: ReferenceFile; url: string; onRetry: () => void; onLocal: (url: string) => void;
}) {
  const [status, setStatus] = useState<'unknown' | 'missing' | 'available'>('unknown');
  const [error, setError] = useState('');
  const [checking, setChecking] = useState(false);

  useEffect(() => {
    // Only probe after a rendering error. Do not offer a broken download for missing originals.
    const controller = new AbortController();
    void fetch(url, { headers: { Range: 'bytes=0-4' }, signal: controller.signal }).then(response => {
      void response.body?.cancel().catch(() => {});
      if (controller.signal.aborted) return;
      if (response.status === 404 || response.status === 410) setStatus('missing');
      else if (response.ok && response.headers.get('Content-Type')?.startsWith('application/pdf')) {
        setStatus('available');
      }
    }).catch(() => { /* Keep the retry action for transient network errors. */ });
    return () => controller.abort();
  }, [url]);

  async function selectLocal(input: HTMLInputElement) {
    const selected = input.files?.[0];
    if (!selected) return;
    input.value = '';
    setChecking(true);
    setError('');
    try {
      if (selected.size > 20 * 1024 * 1024) throw new Error('请选择不超过 20 MB 的原 PDF。');
      if (!window.crypto?.subtle) throw new Error('请通过 localhost 或 HTTPS 打开页面以核对文件版本。');
      const digest = await window.crypto.subtle.digest('SHA-256', await selected.arrayBuffer());
      const version = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('');
      if (version !== file.versionId?.toLowerCase()) throw new Error('文件与引用版本不一致，请选择当时的原 PDF。');
      if (input.isConnected) onLocal(URL.createObjectURL(selected.slice(0, selected.size, 'application/pdf')));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '读取文件失败，请重试。');
    } finally { setChecking(false); }
  }

  return <div className="space-y-3 text-sm">
    <p role="status">{status === 'missing'
      ? '未找到引用时的 PDF 版本。'
      : status === 'available' ? '阅读器无法显示这篇 PDF，可尝试在新标签页打开。' : '暂时无法加载 PDF，请检查后端服务后重试。'}</p>
    <div className="flex flex-wrap items-center gap-3 text-brand-600 dark:text-brand-300">
      <button type="button" className="underline" onClick={onRetry}>重新加载原文</button>
      {status === 'available' && <a className="underline" href={url} target="_blank" rel="noopener noreferrer">打开原文件</a>}
    </div>
    {/^[a-f\d]{64}$/i.test(file.versionId || '') && !url.startsWith('blob:') && (
      <label className="block text-xs text-gray-600 dark:text-slate-300">
        也可选择同一版本的 PDF 恢复全文和高亮。文件仅在本页读取，不会上传。
        <input type="file" accept=".pdf,application/pdf" disabled={checking}
          className="mt-2 block w-full file:mr-2 file:rounded file:border file:px-2 file:py-1"
          onChange={event => void selectLocal(event.currentTarget)} />
      </label>
    )}
    {error && <p role="alert" className="text-red-600">{error}</p>}
    <p className="border-t border-gray-200 pt-3 dark:border-slate-700">引用时保存的原文片段</p>
    <SavedExcerpts sources={file.sources} />
  </div>;
}

function DocumentPreview({ file }: { file: ReferenceFile }) {
  const [failed, setFailed] = useState(false);
  const [localUrl, setLocalUrl] = useState('');
  const handlePdfError = useCallback(() => setFailed(true), []);
  useEffect(() => () => { if (localUrl) URL.revokeObjectURL(localUrl); }, [localUrl]);
  if (file.id === 'attachment') return <AttachmentPreview sources={file.sources} />;
  if (!file.versionId) return <TextPreview file={file} />;
  const url = localUrl || getDocumentFileUrl(file.id, file.versionId);
  if (failed) return <PdfUnavailable file={file} url={url}
    onRetry={() => { setLocalUrl(''); setFailed(false); }}
    onLocal={value => { setLocalUrl(value); setFailed(false); }} />;
  return <Suspense fallback={<p role="status">正在加载 PDF 预览…</p>}>
    <PdfReferencePreview url={url} sources={file.sources} focusedCitation={file.focusedCitation}
      pageJump={file.pageJump} selectionId={file.selectionId} onError={handlePdfError} />
  </Suspense>;
}

export function ReferencePanel({ file, onClose }: { file: ReferenceFile; onClose: () => void }) {
  const versionId = file.versionId || (file.sources[0] && getSourcePdfVersion(file.sources[0]));
  const [width, setWidth] = useState(42);
  const drag = useRef<{ x: number; width: number; parentWidth: number } | null>(null);
  const clamp = (value: number) => Math.max(30, Math.min(68, value));
  return (
    <>
    <div role="separator" tabIndex={0} aria-orientation="vertical" aria-label="调整原文预览宽度"
      aria-valuemin={30} aria-valuemax={68} aria-valuenow={Math.round(width)}
      className="order-last hidden w-2 shrink-0 cursor-col-resize touch-none select-none bg-gray-200 hover:bg-brand-500 focus-visible:bg-brand-500 dark:bg-slate-800 md:block"
      onPointerDown={event => {
        if (event.button !== 0 || !event.isPrimary) return;
        const handle = event.currentTarget;
        drag.current = { x: event.clientX, width, parentWidth: handle.parentElement!.clientWidth };
        handle.setPointerCapture(event.pointerId);
        event.preventDefault();
      }}
      onPointerMove={event => {
        const start = drag.current;
        if (!start || !event.currentTarget.hasPointerCapture(event.pointerId)) return;
        setWidth(clamp(start.width + (start.x - event.clientX) / start.parentWidth * 100));
      }}
      onLostPointerCapture={() => { drag.current = null; }}
      onKeyDown={event => {
        if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
        event.preventDefault();
        setWidth(value => clamp(value + (event.key === 'ArrowLeft' ? 4 : -4)));
      }}
    />
    <aside
      aria-label="原文预览"
      style={{ '--reference-width': width + '%' } as CSSProperties}
      className="order-first flex h-[34dvh] min-h-0 min-w-0 shrink-0 flex-col overflow-hidden border-b border-gray-200 bg-gray-50 dark:border-slate-800 dark:bg-slate-900 md:order-last md:h-auto md:w-[var(--reference-width)] md:border-b-0 md:border-l"
    >
      <header className="flex shrink-0 items-center justify-between gap-3 border-b border-gray-200 px-4 py-3 dark:border-slate-800">
        <div className="min-w-0">
          <p className="text-xs text-gray-500 dark:text-slate-400">原文预览</p>
          <h2 className="truncate text-sm font-semibold" title={file.filename}>{file.filename}</h2>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="关闭原文预览"
          className="shrink-0 rounded-lg p-2 text-slate-600 hover:bg-gray-200 dark:text-slate-300 dark:hover:bg-slate-800"
        >
          <Icon icon="solar:close-circle-linear" className="text-xl" aria-hidden="true" />
        </button>
      </header>
      <div className="min-h-0 flex-1 overflow-auto p-4">
        <DocumentPreview key={JSON.stringify([file.id, versionId])} file={{ ...file, versionId }} />
      </div>
    </aside>
    </>
  );
}

export default function ReferenceSources({
  sources,
  answer,
  onSelect,
}: {
  sources: Source[];
  answer: string;
  onSelect: (file: ReferenceFile) => void;
}) {
  const files = new Map<string, ReferenceFile>();
  for (const source of getCitedSources(sources, answer)) {
    const versionId = getSourcePdfVersion(source);
    const key = versionId ? source.id + ':' + versionId : source.id;
    const file = files.get(key);
    if (file) file.sources.push(source);
    else files.set(key, {
      id: source.id, filename: source.filename, versionId, sources: [source],
    });
  }

  return (
    <div className="space-y-2">
      <p className="text-xs font-semibold text-gray-500 dark:text-slate-400">参考原文</p>
      {Array.from(files, ([key, file]) => (
        <div key={key} className="space-y-1">
        <button
          type="button"
          onClick={() => onSelect(file)}
          className="flex w-full items-center justify-between gap-3 rounded-lg border border-gray-200 bg-gray-50 px-3 py-2 text-left text-xs hover:bg-brand-50 dark:border-slate-700 dark:bg-slate-800 dark:hover:bg-slate-700"
        >
          <span className="break-all font-medium">{file.filename}</span>
          <span className="shrink-0 text-gray-500 dark:text-slate-400">{file.sources.length} 个片段</span>
        </button>

        </div>
      ))}
    </div>
  );
}
