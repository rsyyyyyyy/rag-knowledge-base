import { useState, useEffect, useRef } from 'react';
import { Icon } from '@iconify/react';
import type { ReaderEntry } from './readerOutline';

type FileRecord = { id: string; metadata: { filename: string; folder_id?: unknown } };
type Folder = { id: string; name: string; parent_id: string | null };

export function LibraryTree<T extends FileRecord>({ folders, documents, selected, open }: {
  folders: Folder[]; documents: T[]; selected: string; open: (doc: T) => void;
}) {
  const [query, setQuery] = useState('');
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  const current = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    current.current?.scrollIntoView({ block: 'nearest' });
  }, [selected, documents.length]);
  const term = query.trim().toLowerCase();
  const fallback = folders.find(f => !f.parent_id && f.name === '默认文件夹')?.id ?? '';
  const ids = new Set(folders.map(f => f.id));
  const groups = [...folders];
  if (!fallback) groups.unshift({ id: '', name: '默认文件夹', parent_id: null });
  const files = new Map<string, T[]>();
  for (const doc of documents) {
    const id = String(doc.metadata.folder_id ?? '');
    const folder = ids.has(id) ? id : fallback;
    if (!doc.metadata.filename.toLowerCase().includes(term)) continue;
    if (!files.has(folder)) files.set(folder, []);
    files.get(folder)?.push(doc);
  }
  function branch(folder: Folder, depth: number): React.ReactNode {
    const { id, name } = folder;
    const items = files.get(id) ?? [];
    const children = groups.filter(f => f.parent_id === id && f.id !== id).map(f => branch(f, depth + 1)).filter(Boolean);
    if (term && !items.length && !children.length) return null;
    const expanded = !!term || !collapsed.has(id);
    return <div key={id}>
      <button type="button" aria-expanded={expanded} className="reader-row font-medium" style={{ paddingLeft: 8 + depth * 12 }}
        onClick={() => setCollapsed(old => {
          const copy = new Set(old);
          if (copy.has(id)) copy.delete(id); else copy.add(id);
          return copy;
        })}>
        <Icon icon={expanded ? 'solar:alt-arrow-down-linear' : 'solar:alt-arrow-right-linear'} />
        <Icon icon="solar:folder-bold" className="text-amber-500" />
        <span className="truncate">{name}</span><span className="ml-auto text-xs text-slate-400">{items.length}</span>
      </button>
      {expanded && <>{children}{items.map(doc =>
        <button type="button" key={doc.id} ref={doc.id === selected ? current : undefined} title={doc.metadata.filename}
          aria-current={doc.id === selected ? 'true' : undefined}
          className="reader-row" style={{ paddingLeft: 26 + depth * 12 }}
          onClick={() => { if (selected !== doc.id) open(doc); }}>
          <Icon icon="solar:document-text-linear" className="text-slate-400" />
          <span className="truncate">{doc.metadata.filename}</span>
        </button>)}</>}
    </div>;
  }
  return <section className="reader-library" aria-label="知识库目录">
    <div className="flex items-center gap-2 px-4 pb-2 pt-3 text-xs font-semibold">
      <Icon icon="solar:library-linear" className="text-base text-brand-600" />知识库目录
      <span className="ml-auto font-normal text-slate-400">{documents.length} 篇</span>
    </div>
    <div className="px-3 pb-2">
      <input aria-label="查找文献" type="search" placeholder="查找文献…" value={query} onChange={e => setQuery(e.target.value)}
        className="w-full rounded-lg border border-gray-200 bg-white px-3 py-1.5 text-xs outline-none focus:border-brand-400 dark:border-slate-700 dark:bg-slate-900" />
    </div>
    <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-2">
      {groups.filter(f => f.parent_id == null || !ids.has(f.parent_id)).map(f => branch(f, 0))}
      {term && !files.size && <p className="p-3 text-xs text-slate-500">没有匹配的文献</p>}
    </div>
  </section>;
}

export function ChapterTree({ items, currentPage, jump, hasOutline }: {
  items: ReaderEntry[]; currentPage: number; jump: (item: ReaderEntry) => void; hasOutline: boolean;
}) {
  const [picked, pick] = useState<ReaderEntry>();
  const [folded, fold] = useState<Set<number>>(new Set());
  const active = picked?.pageIndex === currentPage ? items.findIndex(i => i.title === picked.title && i.pageIndex === currentPage)
    : items.reduce((at, item, i) => item.pageIndex <= currentPage && (at < 0 || item.pageIndex > items[at].pageIndex) ? i : at, -1);
  const current = useRef<HTMLDivElement>(null);
  useEffect(() => {
    current.current?.scrollIntoView({ block: 'nearest' });
  }, [active]);
  const hidden = new Set<number>();
  items.forEach((item, i) => {
    if (folded.has(i)) {
      for (let j = i + 1; j < items.length && items[j].level > item.level; j++) hidden.add(j);
    }
  });
  return <nav aria-label={hasOutline ? 'PDF 章节目录' : 'PDF 页码导航'}>
    {!hasOutline && <p className="px-3 py-2 text-xs text-slate-500">未识别到章节标题，按页码浏览。</p>}
    {items.map((item, index) => {
      if (hidden.has(index)) return null;
      const parent = items[index + 1]?.level > item.level;
      const number = item.title.match(/^(\d+(?:\.\d+)*)\s+/)?.[1];
      return <div key={index} ref={index === active ? current : undefined} className="reader-chapter" style={{ marginLeft: Math.min(item.level, 5) * 13 }}
        aria-current={index === active ? 'location' : undefined}>
        {parent ? <button type="button" aria-label={(folded.has(index) ? '展开 ' : '收起 ') + item.title}
          aria-expanded={!folded.has(index)} className="shrink-0 p-1 text-xs text-slate-500 hover:text-brand-600"
          onClick={() => fold(old => {
            const copy = new Set(old);
            if (copy.has(index)) copy.delete(index); else copy.add(index);
            return copy;
          })}>{folded.has(index) ? '▸' : '▾'}</button> : <span className="w-4 shrink-0" />}
        <button type="button" className="flex min-w-0 flex-1 items-baseline gap-2 py-2 pr-2 text-left"
          title={item.title + ' · 第 ' + (item.pageIndex + 1) + ' 页'}
          onClick={() => { pick(item); jump(item); }}>
          {number && <span className="text-xs font-medium tabular-nums text-brand-600 dark:text-brand-300">{number}</span>}
          <span className={'line-clamp-2 min-w-0 flex-1 break-words ' + (!item.level ? 'font-semibold' : '')}>
            {number ? item.title.slice(number.length).trim() : item.title}
          </span>
          {hasOutline && <span className="text-[11px] tabular-nums text-slate-400">{item.pageIndex + 1}</span>}
        </button>
      </div>;
    })}
  </nav>;
}
