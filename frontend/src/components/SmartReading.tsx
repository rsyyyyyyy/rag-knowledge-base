import { useEffect, useRef, useState } from 'react';
import { chapterCard, generateDocumentProfile, getDocumentProfile, getDocumentSections } from '../services/api';
import type { DocumentStructure, ProfileResponse, SmartCard, Source } from '../services/api';
import { displayHeading, readableSections, type ReaderEntry } from './readerOutline';
import { citationRows } from './underlineRows';

export type ReaderPassage = Source & { readingKey?: string };
type Selection = { activeKey?: string; onSelectPassage: (source: ReaderPassage | null) => void };

const labels: Record<string, string> = {
  summary: '论文概述', keywords: '研究关键词', research_problem: '研究问题', contributions: '核心创新',
  methodology: '研究方法', experiments: '实验与发现', limitations: '研究局限',
  key_points: '关键要点', role: '在全文中的作用',
};
const actionStyle = 'rounded-lg bg-brand-600 px-3 py-2 text-xs font-medium text-white hover:bg-brand-700 disabled:opacity-50';

function Card({ value, chapter, activeKey, onSelectPassage }: Selection & {
  value: SmartCard; chapter: boolean;
}) {
  const notes = new Map(value.notes.map(note => [note.id, note]));
  return <div className="divide-y divide-slate-200 break-words dark:divide-slate-700">
    {Object.entries(value.fields).filter(([key]) => Object.hasOwn(labels, key)).map(([key, ids]) => (
      <details key={key} open className="group py-2.5 first:pt-0">
        <summary className="flex cursor-pointer list-none items-center gap-2 text-sm font-semibold hover:text-brand-600 [&::-webkit-details-marker]:hidden">
          <span className="h-3.5 w-0.5 rounded bg-brand-500" />
          {chapter && key === 'summary' ? '本章概述' : labels[key] ?? key}
          <svg aria-hidden="true" className="ml-auto size-4 text-slate-400 group-open:rotate-90" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5"><path d="m6 4 4 4-4 4" /></svg>
        </summary>
        <div className={key === 'keywords' ? 'mt-1.5 flex flex-wrap gap-1.5' : 'mt-1.5 space-y-1.5'}>
        {!ids.length && <p className="text-xs text-gray-500">未提取到有依据的内容</p>}
        {ids.map(id => {
          const note = notes.get(id);
          if (!note) return null;
          return <p key={id} className={key === 'keywords'
            ? 'max-w-full rounded bg-slate-100 px-1.5 py-0.5 text-[13px] leading-5 text-slate-700 dark:bg-slate-800 dark:text-slate-200'
            : 'text-sm leading-[1.65] text-gray-700 dark:text-gray-200'}>
            {note.text}
            {Array.from(note.evidence.reduce((groups, source) => {
              const group = source.section_id + ':' + source.page_index;
              const prev = groups.get(group);
              groups.set(group, prev ? { ...prev, rects: [...(prev.rects ?? []), ...(source.rects ?? [])] } : source);
              return groups;
            }, new Map<string, Source>()).values()).map((source, _index, links) => {
              if (source.page_index == null) return null;
              const page = source.page_index + 1;
              const samePage = links.filter(link => link.page_index === source.page_index);
              const suffix = samePage.length > 1 ? String.fromCharCode(97 + samePage.indexOf(source)) : '';
              const label = (source.section_heading || '参考原文') + ' · 第 ' + page + ' 页';
              const readingKey = JSON.stringify([key, id, source.section_id, page]);
              const active = readingKey === activeKey;
              return <button key={readingKey} type="button" title={active ? '取消高亮 · ' + label : label}
                aria-label={'定位引用 ' + label} aria-pressed={active}
                onClick={() => onSelectPassage(active ? null : {
                  ...source, readingKey, rects: source.rects && citationRows(source.rects),
                })}
                className="relative -top-1 inline-block cursor-pointer whitespace-nowrap rounded px-0.5 align-baseline text-[11px] font-medium leading-4 text-brand-600 hover:bg-brand-100 hover:underline aria-pressed:bg-brand-600 aria-pressed:text-white focus-visible:outline-brand-500 dark:text-brand-300 dark:hover:bg-brand-900/40">
                [p.{page}{suffix}]
              </button>;
            })}
          </p>;
        })}
        </div>
      </details>
    ))}
  </div>;
}

type Props = Selection & { outline: ReaderEntry[]; documentId: string; versionId: string };
export default function SmartReading({ documentId, versionId, activeKey, onSelectPassage, outline }: Props) {
  const [tree, setTree] = useState<DocumentStructure>();
  const [profile, setProfile] = useState<ProfileResponse>();
  const [section, setSection] = useState('');
  const [chapter, setChapter] = useState<SmartCard | null>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [revision, refresh] = useState(0);
  const request = useRef<AbortController | null>(null);
  const generation = tree?.generation;
  const processing = profile?.state === 'queued' || profile?.state === 'processing';
  const result = section ? chapter : profile?.artifact;

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const signal = controller.signal;
    async function poll() {
      try {
        const data = await getDocumentProfile(documentId, versionId, signal);
        if (signal.aborted) return;
        setProfile(data);
        if (['queued','processing','not_ready'].includes(data.state)) timer = setTimeout(poll, 2500);
        if (data.state !== 'not_ready') {
          const structure = await getDocumentSections(documentId, versionId, signal);
          if (!signal.aborted) setTree(structure);
        }
      } catch (e) { if (!signal.aborted) setError(e instanceof Error ? e.message : '读取失败'); }
    }
    void poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [documentId, versionId, revision]);

  useEffect(() => {
    if (!section || !generation) return;
    const controller = new AbortController();
    const signal = controller.signal;
    void chapterCard(documentId, versionId, generation, section, 'read', signal)
      .then(data => { if (!signal.aborted) setChapter(data); })
      .catch(e => { if (!signal.aborted) setError(e.message); });
    return () => controller.abort();
  }, [documentId, versionId, generation, section]);
  useEffect(() => () => request.current?.abort(), []);

  function choose(id: string) {
    setError('');
    if (section !== id) {
      setChapter(undefined);
      onSelectPassage(null);
    }
    setSection(id);
  }
  async function generate() {
    onSelectPassage(null);
    const controller = new AbortController();
    request.current = controller;
    setBusy(true);
    setError('');
    try {
      if (section && generation) {
        const data = await chapterCard(documentId, versionId, generation, section, chapter ? 'refresh' : 'create', controller.signal);
        if (!controller.signal.aborted) setChapter(data);
      } else if (!section) {
        const data = await generateDocumentProfile(documentId, versionId, Boolean(result), controller.signal);
        if (!controller.signal.aborted) { setProfile(data); refresh(n => n + 1); }
      }
    } catch (e) {
      if (!controller.signal.aborted) setError(e instanceof Error ? e.message : '生成失败');
    } finally { if (!controller.signal.aborted) setBusy(false); }
  }

  const selectedTitle = tree?.sections.find(item => item.id === section)?.title;
  const waiting = !section && profile?.state === 'not_ready';
  const generating = busy || (!section && processing);
  const loading = section ? chapter === undefined && !error : !profile;
  const action = result ? '重新生成' : section ? '生成本章总结' : '生成全文卡片';
  return <section aria-label="智能阅读" className="space-y-3 text-gray-900 dark:text-gray-100">
    <div className="flex items-center gap-2">
      <select aria-label="阅读范围" title={selectedTitle ? displayHeading(selectedTitle) : '整篇论文'}
        value={section} disabled={busy} onChange={e => choose(e.target.value)}
        className="h-8 min-w-0 flex-1 cursor-pointer truncate rounded-lg border border-gray-200 bg-white px-2 text-[13px] text-gray-800 hover:border-brand-400 dark:border-slate-600 dark:bg-slate-800 dark:text-gray-100">
        <option value="">整篇论文</option>
        {readableSections(tree?.sections ?? [], outline).map(s => <option key={s.id} value={s.id}>{'　'.repeat(Math.min(4, Math.max(0, s.level - 1)))}{displayHeading(s.title)}</option>)}
      </select>
      {!waiting && !generating && !loading && (
        <button type="button" className={actionStyle + ' h-8 shrink-0'} onClick={() => void generate()}>
          {action}
        </button>
      )}
    </div>
    {error && <p role="alert" className="text-xs text-red-600">{error}</p>}
    {!section && profile?.error && <p role="alert" className="text-xs text-red-600">{profile.error}</p>}
    {waiting ? <p className="text-xs">等待文献解析完成…</p>
      : generating ? <p role="status" className="text-xs text-brand-600">
        {section ? '正在生成本章总结…' : profile?.state === 'queued' ? '论文卡片正在排队…' : '正在阅读全文并校验引句…'}</p>
      : loading ? <p className="text-xs">正在读取…</p>
      : !result && !error && <p className="text-xs text-gray-500">{section ? '按需生成，包含下级章节。' : '尚未生成全文卡片'}</p>}
    {result && <Card key={documentId + ':' + section} value={result} chapter={!!section} activeKey={activeKey} onSelectPassage={onSelectPassage} />}
  </section>;
}
