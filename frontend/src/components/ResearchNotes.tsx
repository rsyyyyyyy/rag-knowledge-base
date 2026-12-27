import { useEffect, useState } from 'react';
import { Button, Input, Modal, Pagination, Popconfirm, Select, message } from 'antd';
import { Icon } from '@iconify/react';
import {
  kindNames, listNotes, readNote, removeNote, saveNote,
  type Draft, type Note, type NoteSummary,
} from '../services/research';
import { EvidenceList, ExportButtons, ResearchText } from './ResearchText';
import { activeCitations } from '../citationLinks';
import { statusLabel } from '../services/provenance';
import type { Source } from '../services/api';
import './research.css';

export function NoteEditor({ draft, onClose, onSaved }: {
  draft: Draft | Note; onClose: () => void; onSaved: (note: Note) => void;
}) {
  const [title, setTitle] = useState(draft.title.slice(0, 200));
  const [body, setBody] = useState(draft.body);
  const [tags, setTags] = useState(draft.tags?.join('，') || '');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const existing = 'id' in draft ? draft : undefined;
  const active = activeCitations(body, draft.sources, true);
  const edited = !!draft.edited || draft.body !== body;
  const generation = draft.generation ?? (draft.kind === 'manual' ? 'manual' : draft.kind === 'annotation' ? 'extract' : 'unknown');

  async function submit() {
    const list = Array.from(new Set(tags.split(/[,，、]/).map(t => t.trim()).filter(Boolean)));
    if (list.length > 12 || list.some(tag => tag.length > 40)) {
      setError('最多 12 个标签，每个标签不超过 40 字。'); return;
    }
    setBusy(true);
    try {
      const saved = await saveNote({
        title, body, kind: draft.kind, tags: list, sources: active.sources, generation, warnings: draft.warnings, edited,
      }, existing);
      onSaved(saved);
    } catch (err) {
      setError(err instanceof Error ? err.message : '笔记保存失败，请重试。');
    } finally { setBusy(false); }
  }

  return <Modal title={existing ? '编辑科研笔记' : '存入科研笔记'} open width={680} zIndex={10500}
    confirmLoading={busy} onCancel={() => !busy && onClose()} onOk={() => void submit()}
    okText="保存笔记" cancelText="取消" maskClosable={false}
    okButtonProps={{ disabled: !title.trim() || !body.trim() || body.length > 100000 || !!active.error }}>
    <div className="my-4 space-y-3">
      <Input aria-label="笔记标题" placeholder="标题" maxLength={200} value={title}
        onChange={event => setTitle(event.target.value)} />
      <Input.TextArea aria-label="笔记正文" placeholder="写下你的观察、想法或下一步实验…" value={body}
        autoSize={{ minRows: 7, maxRows: 16 }} onChange={event => setBody(event.target.value)} />
      <Input aria-label="笔记标签" placeholder="标签，用逗号分隔" value={tags}
        onChange={event => setTags(event.target.value)} />
      <p className="text-xs text-slate-500">{kindNames[draft.kind]} · 支持 Markdown
        {draft.sources.length > 0 && ' · 将保存 ' + active.sources.length + ' 个原文片段及其定位信息'}
      </p>
      <p className="text-xs">{statusLabel({ generation, edited }, active.sources.some(s => s.citation_number))}</p>
      {draft.warnings?.map((w, i) => <p key={i} className="rs-warning">{w}</p>)}
      {active.error && <p role="alert" className="text-red-600">{active.error}</p>}
      {body.length > 100000 && <p role="alert">正文超过 10 万字，请分篇保存。</p>}
      {error && <p role="alert" className="text-red-600">{error}</p>}
    </div>
  </Modal>;
}

export default function ResearchNotes({ onPreview, onEdit, refresh, onWrite }: {
  onWrite: (note: Note) => void;
  onPreview: (source: Source, group: Source[]) => void; onEdit: (draft: Draft | Note) => void; refresh: number;
}) {
  const [query, setQuery] = useState('');
  const [kind, setKind] = useState('');
  const [page, setPage] = useState(1);
  const [notes, setNotes] = useState<NoteSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [changed, setChanged] = useState(0);
  const [expanded, setExpanded] = useState('');
  const [current, setCurrent] = useState<Note | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(true);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    const timeout = window.setTimeout(() => {
      setBusy(true);
      setError('');
      void listNotes(query.trim(), kind, (page - 1) * 12, signal).then(data => {
        if (signal.aborted) return;
        if (!data.notes.length && page > 1) { setPage(1); return; }
        setNotes(data.notes);
        setTotal(data.total);
        setExpanded('');
        setCurrent(null);
      }).catch(err => { if (!signal.aborted) setError(err.message); })
        .finally(() => { if (!signal.aborted) setBusy(false); });
    }, 180);
    return () => { window.clearTimeout(timeout); controller.abort(); };
  }, [query, kind, page, refresh, changed]);
  useEffect(() => {
    if (!expanded) return;
    const controller = new AbortController();
    void readNote(expanded, controller.signal).then(note => {
      if (!controller.signal.aborted) setCurrent(note);
    }).catch(err => {
      if (!controller.signal.aborted) { setExpanded(''); message.error(err.message); }
    });
    return () => controller.abort();
  }, [expanded]);
  async function discard(note: NoteSummary) {
    try { await removeNote(note); setChanged(c => c + 1); }
    catch (err) { message.error(err instanceof Error ? err.message : '删除失败'); }
  }
  return <section aria-label="科研笔记">
    <div className="mb-5 flex flex-wrap items-center gap-2">
      <Input allowClear aria-label="搜索笔记" style={{ flex: '1 1 225px' }} maxLength={200}
        placeholder="搜索标题、正文、标签或论文名" value={query}
        onChange={e => { setPage(1); setQuery(e.target.value); }} />
      <Select aria-label="按笔记来源筛选" value={kind} style={{ width: 138 }}
        options={[{value:'', label:'所有来源'}, ...Object.entries(kindNames).map(([value, label]) => ({value, label}))]}
        onChange={value => { setPage(1); setKind(value); }} />
      <Button type="primary" onClick={() => onEdit({ title: '', body: '', sources: [], kind: 'manual' })}>新建笔记</Button>
    </div>
    {error ? <p role="alert">{error} <Button onClick={() => setChanged(c => c + 1)}>重试</Button></p>
      : busy ? <p role="status">正在读取笔记…</p>
      : !total ? <div className="rs-empty">
        <h3>{query || kind ? '未找到匹配的笔记' : '把原文和你的想法放在一起'}</h3>
        <p>{query || kind ? '试试其他关键词或来源。' : '在论文标注、图表解读或问答下点击「存入笔记」，这里会保留原文位置。'}</p>
      </div>
      : <div className="space-y-3">
        {notes.map(note => <article key={note.id} className="rs-surface">
          <button className="block w-full text-left" aria-expanded={expanded === note.id}
            onClick={() => { setCurrent(null); setExpanded(expanded === note.id ? '' : note.id); }}>
            <span className="flex flex-wrap items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
              <span className="font-medium text-brand-600 dark:text-brand-300">{kindNames[note.kind]}</span>
              {new Date(note.updated_at).toLocaleString('zh-CN')}
              {note.tags.map(tag => <span key={tag} className="rs-tag">#{tag}</span>)}
              <Icon className="ml-auto text-lg" icon={expanded === note.id ? 'solar:alt-arrow-up-linear' : 'solar:alt-arrow-down-linear'} />
            </span>
            <span className="mt-2 block break-words font-semibold">{note.title}</span>
            {expanded !== note.id && <span className="mt-1 line-clamp-2 break-words text-sm text-slate-500 dark:text-slate-400">
              {note.preview.replace(/\]\(#evidence-\d+\)/g, ']')}
            </span>}
          </button>
          {expanded === note.id && (current?.id === note.id ? <div className="mt-4">
            <p className="mb-2 text-xs">{statusLabel(current, current.verification === 'source_linked_review_required')}</p>
            {current.warnings?.map((w, i) => <p key={i} className="rs-warning">{w}</p>)}
            <ResearchText body={current.body} sources={current.sources} onPreview={source => onPreview(source, current.sources)} />
            <EvidenceList sources={current.sources} onPreview={source => onPreview(source, current.sources)} />
            <div className="mt-4 flex flex-wrap gap-2">
              <Button size="small" type="primary" onClick={() => onEdit(current)}>编辑</Button>
              {current.kind === 'writing' && <Button size="small" onClick={() => onWrite(current)}>继续写作</Button>}
              <ExportButtons {...current} />
              <Popconfirm title="删除这篇笔记？" description="原论文和 PDF 标注会保留。" okText="删除" cancelText="取消"
                onConfirm={() => discard(note)}>
                <Button size="small" danger>删除</Button>
              </Popconfirm>
            </div>
          </div> : <p role="status">正在读取…</p>)}
        </article>)}
        <Pagination current={page} pageSize={12} total={total} hideOnSinglePage showSizeChanger={false} onChange={setPage} />
      </div>}
  </section>;
}
