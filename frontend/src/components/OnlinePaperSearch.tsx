import { useEffect, useState } from 'react';
import { Input, Modal } from 'antd';
import { searchOnlinePapers, type OnlinePaper } from '../services/api';
import OnlinePaperActions, { OnlinePaperProvider } from './OnlinePaperActions';
import { rankVersions } from './citationModel';
import type { OnlinePaperAttachment } from './onlinePaperFlow';

export default function OnlinePaperSearch({ open, onClose, onAttach, onImport, chatBusy, initialQuery = '' }: {
  initialQuery?: string;
  open: boolean;
  chatBusy: boolean;
  onClose: () => void;
  onAttach: (attachment: OnlinePaperAttachment, notice?: string) => void;
  onImport: () => void;
}) {
  return <OnlinePaperProvider active={open} chatBusy={chatBusy}
    onAttach={(attachment, notice) => { onAttach(attachment, notice); onClose(); }}
    onImport={() => { onImport(); onClose(); }}>
    {open && <PaperSearchDialog onClose={onClose} initialQuery={initialQuery}/>}
  </OnlinePaperProvider>;
}

// Citation lookups inherit the workbench's existing temporary reading and import handlers.
export function PaperSearchDialog({onClose,initialQuery,expectedDoi,autoSearch=false}:{
  onClose:()=>void; initialQuery:string; autoSearch?:boolean; expectedDoi?:string;
}) {
  const [query, setQuery] = useState(initialQuery);
  const [papers, setPapers] = useState<OnlinePaper[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const [searching,setSearching] = useState(autoSearch);
  useEffect(()=>{
    if (!autoSearch) return;
    const timer=window.setTimeout(()=>void search(initialQuery),0);
    return ()=>window.clearTimeout(timer);
  }, [initialQuery,autoSearch]);

  async function search(text:string) {
    if (text.trim().length < 2) return;
    setError('');
    setPapers(null);
    setSearching(true);
    try {
      setPapers(await searchOnlinePapers(text.trim().slice(0,500)));
    } catch (err) {
      setError(err instanceof Error ? err.message : '检索失败。');
    } finally {
      setSearching(false);
    }
  }

  const results=autoSearch ? rankVersions(papers || [],initialQuery,expectedDoi)
    : (papers || []).map(paper=>({paper,match:''}));
  return <Modal title={autoSearch?'查找论文全文':'联网找论文'} open onCancel={busy ? undefined : onClose}
    closable={!busy} maskClosable={!busy} keyboard={!busy} footer={null} width={720}>
    <Input.Search aria-label="论文标题、DOI 或主题" placeholder="输入论文标题、DOI 或主题"
      value={query} onChange={event => setQuery(event.target.value)} onSearch={() => {if (!searching && !busy) void search(query)}}
      enterButton="搜索" loading={searching} disabled={busy || searching} maxLength={500} />
    <p className="my-2 text-xs text-gray-500">使用 OpenAlex 检索，必要时向 arXiv、Crossref 发送检索词。请核对版本，全文取决于开放权限。</p>
    {error && <p role="alert" className="my-2 text-sm text-red-600">{error}</p>}
    {papers?.length === 0 && <p className="my-3 text-sm">没有找到论文，试试完整标题或 DOI。</p>}
    <div className="mt-3 max-h-[55vh] space-y-3 overflow-y-auto">
        {results.map(({paper,match}) => <article key={paper.id} className="space-y-2 rounded-lg border border-gray-200 p-3">
          <a href={paper.source_url} target="_blank" rel="noreferrer" className="font-medium text-brand-700">
            {paper.title}
          </a>
          <p className="text-xs text-gray-500">
            {match && <strong className={match==='其他候选'?'mr-2':'mr-2 text-brand-700'}>{match}</strong>}
            {[paper.provider || 'OpenAlex', paper.year, paper.authors.join('、')].filter(Boolean).join(' · ')}
          </p>
          {paper.abstract && <details className="text-xs"><summary className="cursor-pointer">查看摘要</summary>
            <p className="mt-1 whitespace-pre-wrap">{paper.abstract}</p>
          </details>}
          {!paper.pdf_url && !paper.can_download && <a href={paper.source_url} target="_blank" rel="noreferrer"
            className="text-xs text-brand-700 underline dark:text-brand-400">前往出版页或题录查找全文 ↗</a>}
          <OnlinePaperActions onImported={autoSearch?onClose:undefined} paper={paper} disabled={busy} onBusyChange={setBusy} />
        </article>)}
    </div>
  </Modal>;
}
