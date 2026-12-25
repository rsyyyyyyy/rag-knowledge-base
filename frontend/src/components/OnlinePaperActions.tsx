import { createContext, useContext, useLayoutEffect, useRef, useState } from 'react';
import { Button, message } from 'antd';
import { downloadOnlinePaper, parseFileOnly, uploadDocument, type OnlinePaper } from '../services/api';
import { prepareOnlinePaper, type OnlinePaperAttachment, type PaperAction } from './onlinePaperFlow';

interface Handlers {
  active: boolean;
  chatBusy: boolean;
  onAttach: (attachment: OnlinePaperAttachment, notice?: string) => void;
  onImport: () => void;
}

const PaperContext = createContext<Handlers | null>(null);
const client = { downloadOnlinePaper, parseFileOnly, uploadDocument };

export function OnlinePaperProvider({ children, ...handlers }: Handlers & { children: React.ReactNode }) {
  return <PaperContext.Provider value={handlers}>{children}</PaperContext.Provider>;
}

interface Props {
  paper: OnlinePaper;
  onImported?: (documentId: string) => void;
  // The search dialog locks all rows while a PDF is being processed.
  disabled?: boolean;
  onBusyChange?: (busy: boolean) => void;
}

export default function OnlinePaperActions(props: Props) {
  return <PaperControls key={props.paper.id} {...props} />;
}

function PaperControls({paper, onImported, disabled, onBusyChange}: Props) {
  const context = useContext(PaperContext);
  const [pending, setPending] = useState<PaperAction | null>(null);
  const [error, setError] = useState('');
  const [saved, setSaved] = useState(false);
  const generation = useRef(0);
  // A late response must not replace a chat after a tab or candidate change.
  useLayoutEffect(() => () => { generation.current++; }, [context?.active, context?.chatBusy]);
  if (!context) return null;
  const { active, chatBusy, onAttach, onImport } = context;

  async function run(action: PaperAction) {
    if (!active || pending || disabled || (action !== 'save' && chatBusy)) return;
    const current = generation.current;
    setError('');
    setPending(action);
    onBusyChange?.(true);
    try {
      const result = await prepareOnlinePaper(paper, action, client);
      if (result.kind === 'saved') {
        message.success(result.duplicate ? '这篇论文已在知识库中。' : '已提交到知识库，正在等待索引。');
        setSaved(true);
        if (current === generation.current) onImported?.(result.documentId);
        onImport();
      } else if (current === generation.current) {
        onAttach(result.attachment, result.notice);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : '论文处理失败，请稍后重试。');
    } finally {
      setPending(null);
      onBusyChange?.(false);
    }
  }

  const locked = !!pending || disabled;
  return <>
    <div className="flex flex-wrap items-center gap-2">
      {paper.can_download && <>
        <Button size="small" disabled={locked || chatBusy} loading={pending === 'pdf'}
          onClick={() => void run('pdf')}>{pending === 'pdf' ? '正在读取 PDF' : '临时阅读 PDF'}</Button>
        <Button size="small" disabled={locked || saved} loading={pending === 'save'}
          onClick={() => void run('save')}>{saved ? '已提交入库' : '加入知识库'}</Button>
      </>}
      {paper.abstract?.trim() && <Button size="small" disabled={locked || chatBusy}
        onClick={() => void run('abstract')}>仅用摘要提问</Button>}
      {paper.pdf_url && <a href={paper.pdf_url} target="_blank" rel="noreferrer"
        className="text-xs text-brand-700 underline dark:text-brand-400">开放 PDF ↗</a>}
    </div>
    {chatBusy && (paper.can_download || paper.abstract) &&
      <p className="text-xs" role="status">请等待当前问答结束后再临时阅读。</p>}
    {error && <p role="alert" className="text-xs text-red-600 dark:text-red-400">{error}</p>}
  </>;
}
