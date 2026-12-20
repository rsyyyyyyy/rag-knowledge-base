import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import { generateDocumentSummary, getDocumentSections } from '../services/api';
import type { DocumentStructure, DocumentSummary } from '../services/api';
import { ResearchModelSettings } from './ResearchModelSettings';
import { useResearchModels } from './useResearchModels';

export interface SummaryControls {
  open: (sectionId?: string) => void;
}

interface Props {
  documentId: string;
  versionId?: string;
  onRead: (id: string) => void;
}

const DocumentSummaryPanel = forwardRef<SummaryControls, Props>(function DocumentSummaryPanel(
  { documentId, versionId, onRead }, ref,
) {
  const [structure, setStructure] = useState<DocumentStructure>();
  const [loadError, setLoadError] = useState('');
  const [selected, setSelected] = useState('');
  const [results, setResults] = useState<Record<string, DocumentSummary>>({});
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const request = useRef<AbortController | null>(null);
  const models = useResearchModels(false);
  const section = structure?.sections.find(item => item.id === selected);
  const result = results[selected];

  useEffect(() => {
    const controller = new AbortController();
    if (versionId) {
      void getDocumentSections(documentId, versionId, controller.signal).then(data => {
        if (!controller.signal.aborted) setStructure(data);
      }).catch(reason => {
        if (!controller.signal.aborted) setLoadError(reason instanceof Error ? reason.message : '读取章节失败');
      });
    }
    return () => { controller.abort(); request.current?.abort(); };
  }, [documentId, versionId]);

  async function generate(id: string) {
    if (request.current) return;
    setError('');
    const controller = new AbortController();
    request.current = controller;
    setBusy(true);
    const timer = setTimeout(() => controller.abort(), 110000);
    try {
      const response = await generateDocumentSummary(documentId, versionId, id, structure?.generation, controller.signal);
      if (!controller.signal.aborted) setResults(old => ({ ...old, [id]: response }));
    } catch (reason) {
      setError(controller.signal.aborted ? '等待摘要超时，请检查模型连接后重试。' :
        reason instanceof TypeError ? '无法连接总结服务，请检查本机后端。' :
        reason instanceof Error ? reason.message : '未能生成摘要，请重试。');
    } finally {
      clearTimeout(timer);
      request.current = null;
      setBusy(false);
    }
  }

  useImperativeHandle(ref, () => ({
    open(id = '') {
      if (request.current) return;
      if (id && !structure?.sections.some(item => item.id === id)) {
        setError('未找到该章节，请重新打开文献后再试。');
        return;
      }
      setSelected(id);
      setError('');
      if (!results[id]) void generate(id);
    },
  }));

  return (
    <section className="space-y-3" aria-label="智能总结">
      <label className="block text-sm font-medium">
        总结范围
        <select value={selected} disabled={busy}
          onChange={event => { setSelected(event.target.value); setError(''); }}
          className="mt-2 w-full rounded-lg border border-gray-300 bg-white p-2 dark:border-slate-600 dark:bg-slate-800">
          <option value="">整篇文档</option>
          {structure?.sections.map(item => (
            <option key={item.id} value={item.id}>
              {'　'.repeat(Math.min(4, Math.max(0, item.level - 1)))}{item.title}
            </option>
          ))}
        </select>
      </label>
      {loadError && <p className="text-xs text-amber-700">{loadError} 仍可总结全文。</p>}
      {structure && !structure.sections.length && <p className="text-xs text-gray-500">暂无可读取的章节，可先总结全文。</p>}
      <p className="text-xs leading-5 text-gray-500 dark:text-gray-400">
        {selected ? '提炼本章（含子节）的主要任务、做法与结论。' : '概括研究问题、核心方法、主要结果与局限。'}
        生成时将所选范围的材料发送给 DeepSeek。
      </p>
      <div className="flex flex-wrap items-center gap-2">
        <button type="button" disabled={busy} onClick={() => void generate(selected)}
          className="rounded-lg bg-brand-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-brand-700 disabled:opacity-50">
          {busy ? '生成中…' : result ? '重新生成' : selected ? '总结本章' : '总结全文'}
        </button>
        <ResearchModelSettings controller={models} disabled={busy} compact />
      </div>
      {section && <button type="button" onClick={() => onRead(selected)} className="text-xs text-brand-600 hover:underline">
        查看本章原文{section.page_start != null && ' · 第 ' + (section.page_start + 1) + ' 页起'}
      </button>}
      {busy && <p role="status" className="text-sm text-gray-500">正在生成{selected ? '本章' : '全文'}中文摘要…</p>}
      {error && <p role="alert" className="break-words text-sm text-red-600 dark:text-red-400">{error}</p>}
      {result && <article className="space-y-2 border-t border-gray-200 pt-3 dark:border-slate-700">
        <h3 className="break-words text-sm font-semibold">{result.section_title || '全文摘要'}</h3>
        <p className="whitespace-pre-wrap break-words text-sm leading-7">{result.summary}</p>
        <p className="text-xs leading-5 text-gray-500">{result.model_used}{result.sampled && ' · 篇幅较长，已从所选范围分段抽取材料。'}</p>
      </article>}
    </section>
  );
});

export default DocumentSummaryPanel;
