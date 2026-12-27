import { useMemo, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Button, message } from 'antd';
import { citationNumberFromHref, remarkCitationLinks } from '../citationLinks';
import type { Source } from '../services/api';
import { exportResearch } from '../services/research';
import type { Provenance } from '../services/provenance';
import ArchitectureFigure from './ArchitectureFigure';
import { manuscriptFigures } from './manuscriptFigures';

export type Preview = (source: Source) => void;

export function EvidenceLink({ source, onPreview, showPage }: { source: Source; onPreview: Preview; showPage?: boolean }) {
  const page = source.page_index == null ? '' : ' · 第 ' + (source.page_index + 1) + ' 页';
  return <button type="button" className="rs-citation" onClick={() => onPreview(source)}
    aria-label={'查看引用 ' + source.citation_number + page}
    title={source.filename + page + '\n' + source.excerpt.slice(0, 240)}>
    {showPage ? '[' + source.citation_number + ']' + (page || ' 查看原文') + ' ↗' : source.citation_number}
  </button>;
}

export function ResearchText({ body, sources, onPreview, onEditFigure }: {body: string; sources: Source[]; onPreview: Preview;
  onEditFigure?: (figure: ReturnType<typeof manuscriptFigures>[number]) => void }) {
  const byNumber = new Map(sources.flatMap(s => s.citation_number ? [[s.citation_number, s] as const] : []));
  const figures = useMemo(() => new Map(manuscriptFigures(body).map(f => [f.first, f])), [body]);
  return <div className="chat-markdown rs-reading">
    <ReactMarkdown remarkPlugins={[remarkGfm, [remarkCitationLinks, new Set(byNumber.keys())]]} components={{
      pre: ({ node, children }) => {
        const figure = figures.get(node?.position?.start.line ?? -1);
        return figure ? <><ArchitectureFigure graph={figure.graph} inline />
          {onEditFigure && <div className="aw-figure-edit"><Button size="small" onClick={()=>onEditFigure(figure)}>编辑此图</Button></div>}
        </> : <pre>{children}</pre>;
      },
      a: ({ href, children }) => {
        const n = citationNumberFromHref(href);
        if (n == null) return <a href={href} target="_blank" rel="noreferrer">{children}</a>;
        const source = byNumber.get(n);
        return source ? <EvidenceLink source={source} onPreview={onPreview} />
          : <span className="text-amber-700">[引用 {n} 缺失]</span>;
      },
      img: ({ alt }) => <span>{alt}</span>,
    }}>{body}</ReactMarkdown>
  </div>;
}

export function EvidenceList({ sources, onPreview, paper }: {
  sources: Source[];
  onPreview: Preview;
  paper?: { label: string; filename: string; title: string };
}) {
  if (!sources.length && !paper) return null;
  const pages = [...new Set(sources.flatMap(s => s.page_index == null ? [] : [s.page_index + 1]))].sort((a, b) => a - b);
  return <details className="mt-4 border-t border-slate-200 pt-3 text-sm [overflow-wrap:anywhere] dark:border-slate-700">
    <summary className="cursor-pointer font-medium" title={paper?.title}>
      {paper ? <>
        {paper.label}
        <span className="ml-3 text-xs font-normal text-slate-500 dark:text-slate-400">
          {sources.length ? sources.length + ' 处原文' : '暂无可核对的引用'}
          {!!pages.length && ' · 第 ' + pages.slice(0, 6).join('、') + ' 页' + (pages.length > 6 ? '等' : '')}
        </span>
      </> : '查看原文片段（' + sources.length + '）'}
    </summary>
    {paper && <div className="mt-2 text-xs leading-5">
      <p>{paper.title}</p>
      {paper.filename !== paper.title && <p className="text-slate-500 dark:text-slate-400">{paper.filename}</p>}
    </div>}
    {sources.map((source, index) => <div key={index} className="mt-3 text-xs">
      <button className="text-left font-medium text-brand-600 hover:underline dark:text-brand-300"
        onClick={() => onPreview(source)}>
        {source.citation_number && '[' + source.citation_number + '] '}{paper ? '查看原文' : source.filename}
        {source.page_index != null && ' · 第 ' + (source.page_index + 1) + ' 页'} ↗
      </button>
      <p className="mt-1 max-h-28 overflow-auto whitespace-pre-wrap break-words leading-5 text-slate-500 dark:text-slate-400">
        {source.excerpt}
      </p>
    </div>)}
  </details>;
}

export function ExportButtons({ title, body, sources, ...status }: {title: string; body: string; sources: Source[]} & Provenance) {
  const [busy, setBusy] = useState('');
  async function download(format: 'docx' | 'md') {
    setBusy(format);
    try { await exportResearch(title, body, sources, format, status); }
    catch (err) { message.error(err instanceof Error ? err.message : '导出失败'); }
    finally { setBusy(''); }
  }
  return <>{(['docx', 'md'] as const).map(format => <Button key={format} size="small"
    disabled={!body.trim() || !!busy} loading={busy === format} onClick={() => void download(format)}>
    导出 {format === 'md' ? 'Markdown' : 'Word'}
  </Button>)}</>;
}
