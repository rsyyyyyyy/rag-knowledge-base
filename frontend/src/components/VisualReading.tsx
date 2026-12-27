import { useCallback, useEffect, useRef, useState, type PointerEvent } from 'react';
import { Modal } from 'antd';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { citationNumberFromHref, remarkCitationLinks } from '../citationLinks';
import { ResearchModelSettings } from './ResearchModelSettings';
import { useResearchModels } from './useResearchModels';
import { API_BASE_URL, type Source } from '../services/api';
import { researchError } from '../services/research';
import { readVisualStream } from '../services/visualStream';

type Rect = NonNullable<Source['rects']>[number];
interface Region {
  page_index: number;
  kind: 'figure' | 'table' | 'formula';
  label: string;
  rect: Rect;
}
interface VisualIndex {
  regions: Region[];
  skipped: number[];
  filename: string;
  page_count: number;
  next_offset: number | null;
  vision_available: boolean;
  vision_label?: string;
  text_available?: boolean;
  stream_available?: boolean;
}
interface Result {
  answer: string;
  mode: 'text' | 'vision' | 'extract';
  source: Source;
  sources?: Source[];
  model_label?: string;
  warning?: string;
  question: string;
  partial?: boolean;
}
interface Props {
  documentId: string;
  versionId: string;
  onPreview: (source: Source) => void;
  onSaveNote?: (body: string, sources: Source[], status: { generation: 'extract' | 'model'; warnings: string[] }) => void;
}

const labels = { figure: '插图', table: '表格', formula: '公式' };
function regionTitle(item: Region) {
  const number = item.kind === 'formula'
    ? item.label.match(/(?:^|\s)[（(]\s*((?:[a-z]\.)?\d+(?:[.-]\d+)*[a-z]?)\s*[)）]\s*$/i)?.[1]
    : item.label.match(/^(?:fig(?:ure)?\.?|table|图|表)\s*([A-Z]?\d+(?:[.-]\d+)*|[IVXLCDM]+)/i)?.[1];
  const type = labels[item.kind];
  return number ? type + ' ' + number : type;
}

// Show the original typesetting. A PDF's text layer often places a fraction's
// numerator and denominator on separate rows, or omits the operator entirely.
function FormulaPreview({ item, src }: { item: Region; src: string }) {
  const [pageRatio, setPageRatio] = useState(0.75);
  const [left, top, right, bottom] = item.rect;
  const w = right - left, h = bottom - top;
  const ratio = pageRatio * w / h;
  if (!pageRatio) return <span className="mt-1 line-clamp-2 break-words">{item.label}</span>;
  return (
    <span className="mt-1.5 block rounded bg-white py-1">
      <span className="relative mx-auto block w-full overflow-hidden"
        style={{ aspectRatio: ratio, maxWidth: Math.min(94 * ratio, 1100 * w) }}>
        <img src={src} alt={regionTitle(item) + '原文'} loading="lazy" decoding="async" draggable={false}
          className="pointer-events-none absolute max-w-none"
          onLoad={({ currentTarget }) => setPageRatio(currentTarget.naturalWidth / currentTarget.naturalHeight)}
          onError={() => setPageRatio(0)}
          style={{ left: -100 * left / w + '%', top: -100 * top / h + '%',
            width: 100 / w + '%', height: 100 / h + '%' }} />
      </span>
    </span>
  );
}

const suggestions = {
  table: '提取关键实验数据，比较各方法与基线的差异，写出计算过程。',
  figure: '解释图中标记、趋势和关键结论，明确哪些数值能从图中读出。',
  formula: '解释这个公式中的符号、运算步骤和含义，标出无法确认的部分。',
};
const outline = 'rounded-lg border border-gray-300 px-2 py-1.5 text-xs hover:border-brand-500 disabled:opacity-50 dark:border-slate-600';
const action = 'rounded-lg bg-brand-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-brand-700 disabled:opacity-50';
const link = 'text-xs font-medium text-brand-600 hover:underline dark:text-brand-300';

async function readResponse<T>(response: Response): Promise<T> {
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) throw researchError(response.status, data?.detail);
  return data;
}

function VisualResult({ result, onPreview, onSaveNote }: Pick<Props, 'onPreview' | 'onSaveNote'> & { result: Result }) {
  // The selection is always source 1. Keep the server's numbering even when a citation is skipped.
  const sources = new Map<number, Source>([[1, { ...result.source, citation_number: 1, preview_outline: true }]]);
  for (const source of result.sources ?? []) {
    const n = source.citation_number;
    if (n && n > 1 && Number.isInteger(n)) sources.set(n, source);
  }
  const [activeNumber, setActiveNumber] = useState(1);
  const activeSource = sources.get(activeNumber);
  const extract = result.mode === 'extract';
  const title = extract ? '原文取证 · 本地提取' : result.mode === 'vision' ? 'AI 分析 · 图像解读' : 'AI 分析 · 文字解读';
  const pageLabel = (n: number, source: Source) =>
    (n === 1 ? '核对选区' : '正文') + (source.page_index == null ? '' : ' · 第 ' + (source.page_index + 1) + ' 页');
  const preview = (n: number, source: Source) => {
    setActiveNumber(n);
    onPreview(source);
  };
  function save() {
    const body = [result.question + ' [1](#evidence-1)', title + (result.model_label ? ' · ' + result.model_label : ''),
      result.answer].filter(Boolean).join('\n\n');
    onSaveNote?.(body, Array.from(sources.values()),
      { generation: extract ? 'extract' : 'model', warnings: result.warning ? [result.warning] : [] });
  }

  return (
    <section aria-label="解读结果" className="space-y-3 break-words rounded-lg bg-gray-50 p-3 dark:bg-slate-800">
      <p className="text-xs font-medium text-brand-700 dark:text-brand-300">{title}{result.model_label && ' · ' + result.model_label}</p>
      {result.warning && <p role="status" className="rounded bg-amber-50 p-2 text-xs leading-5 text-amber-800 dark:bg-amber-900/25 dark:text-amber-200">{result.warning}</p>}
      {extract ? (
        <pre className="max-h-80 overflow-auto text-xs leading-5">{result.answer}</pre>
      ) : (
        <>
          <p className="font-medium">{result.question}</p>
          <div className="chat-markdown space-y-1 overflow-x-auto leading-6">
            <ReactMarkdown remarkPlugins={[remarkGfm, [remarkCitationLinks, new Set(sources.keys())]]}
              disallowedElements={['img']} components={{
                a: ({ href, children }) => {
                  const n = citationNumberFromHref(href);
                  const source = n && sources.get(n);
                  if (!source || !n) return <span>{children}</span>;
                  return <button type="button" className={link} title={pageLabel(n, source)}
                    aria-label={'查看引用 ' + n + ' ' + pageLabel(n, source)} onClick={() => preview(n, source)}>[{n}]</button>;
                },
              }}>{result.answer}</ReactMarkdown>
          </div>
        </>
      )}
      <div className="space-y-2 border-t border-slate-200 pt-2 dark:border-slate-600">
        <p className="text-xs font-medium">{extract ? '原文位置' : '回答依据'} · 点击定位，数值请核对原文</p>
        <div className="flex flex-wrap gap-1.5">
          {Array.from(sources, ([n, source]) => (
            <button key={n} type="button" aria-pressed={n === activeNumber}
              className={outline + (n === activeNumber ? ' bg-brand-50 text-brand-700 dark:bg-brand-900/30 dark:text-brand-300' : '')}
              onClick={() => preview(n, source)}>[{n}] {pageLabel(n, source)}</button>
          ))}
        </div>
        {!extract && activeSource?.excerpt && (
          <details key={activeNumber} className="text-xs text-slate-600 dark:text-slate-300" open={activeNumber > 1}>
            <summary className="cursor-pointer">查看{activeNumber === 1 ? '选区文字' : '正文片段'} [{activeNumber}]</summary>
            <p className="mt-1 max-h-36 overflow-auto whitespace-pre-wrap leading-5">{activeSource.excerpt}</p>
          </details>
        )}
        {onSaveNote && <button type="button" className={link} onClick={save}>存入笔记</button>}
      </div>
    </section>
  );
}

function CropDialog({ src, page, initial, onSelect, onClose }: {
  src: string;
  page: number;
  initial: Rect;
  onSelect: (rect: Rect) => void;
  onClose: () => void;
}) {
  const [rect, setRect] = useState<Rect | null>(initial);
  const [status, setStatus] = useState<'loading' | 'error' | 'ready'>('loading');
  const start = useRef<[number, number] | null>(null);
  const valid = rect && rect[2]-rect[0] >= .005 && rect[3]-rect[1] >= .005;

  function position(event: PointerEvent<HTMLDivElement>): [number, number] {
    const bounds = event.currentTarget.getBoundingClientRect();
    const clamp = (n: number) => Math.min(1, Math.max(0, n));
    return [clamp((event.clientX-bounds.left) / bounds.width), clamp((event.clientY-bounds.top) / bounds.height)];
  }
  function drag(event: PointerEvent<HTMLDivElement>) {
    if (!start.current || !event.isPrimary) return;
    const [x, y] = position(event);
    const [sx, sy] = start.current;
    setRect([Math.min(x, sx), Math.min(y, sy), Math.max(x, sx), Math.max(y, sy)]);
  }

  return (
    <Modal open zIndex={10100} width={830} style={{ top: 20 }} title={'第 ' + page + ' 页 · 调整范围'}
      onCancel={onClose} footer={(
        <div className="flex flex-wrap justify-end gap-2">
          <button type="button" className={outline} onClick={() => setRect([0, 0, 1, 1])}>选中整页</button>
          <button type="button" className={outline} onClick={onClose}>取消</button>
          <button type="button" className={action} disabled={!valid || status !== 'ready'} onClick={() => {
            if (rect) onSelect(rect);
          }}>使用选区</button>
        </div>
      )}>
      <p className="mb-3 text-xs text-slate-600">按住并拖动鼠标框选。建议包含表头、单位、图例或公式定义。再次拖动可重选。</p>
      {status === 'error' && <p role="alert">无法加载页面，请重新打开文献。</p>}
      {status === 'loading' && <p role="status">正在加载页面…</p>}
      <div className="max-h-[70vh] overflow-auto rounded-md border border-gray-200">
        <div className="relative cursor-crosshair touch-none select-none"
          onPointerDown={event => {
            if (!event.isPrimary || event.button !== 0 || status !== 'ready') return;
            event.currentTarget.setPointerCapture(event.pointerId);
            start.current = position(event);
            setRect(null);
          }}
          onPointerMove={drag}
          onPointerUp={event => { drag(event); start.current = null; }}
          onPointerCancel={() => { start.current = null; }}>
          <img src={src} draggable={false} className="pointer-events-none block w-full" alt={'PDF 第 ' + page + ' 页'}
            onLoad={() => setStatus('ready')} onError={() => setStatus('error')} />
          {rect && <div aria-label="框选范围" className="pointer-events-none absolute border-2 border-blue-600 bg-blue-400/15"
            style={{ left: rect[0]*100+'%', top: rect[1]*100+'%', width: (rect[2]-rect[0])*100+'%', height: (rect[3]-rect[1])*100+'%' }} />}
        </div>
      </div>
    </Modal>
  );
}

function Reader({ documentId, versionId, onPreview, onSaveNote }: Props) {
  const base = API_BASE_URL + '/documents/' + encodeURIComponent(documentId) + '/visual';
  const query = '?version_id=' + encodeURIComponent(versionId);
  const [index, setIndex] = useState<VisualIndex | null>(null);
  const [offset, setOffset] = useState(0);
  const [retry, setRetry] = useState(0);
  const [scanning, setScanning] = useState(true);
  const [scanError, setScanError] = useState('');
  const [keyword, setKeyword] = useState('');
  const [filter, setFilter] = useState('');
  const [adjusting, setAdjusting] = useState(false);
  const questionBox = useRef<HTMLTextAreaElement>(null);
  const [selected, setSelected] = useState<Region | null>(null);
  const [question, setQuestion] = useState('');
  const [vision, setVision] = useState(false);
  const [compatible, setCompatible] = useState(false);
  const models = useResearchModels(false);
  const output = useRef<HTMLDivElement>(null);
  const [includeContext, setIncludeContext] = useState(true);
  const [stage, setStage] = useState('');
  const [seconds, setSeconds] = useState(0);
  const [draft, setDraft] = useState('');
  const [passages, setPassages] = useState<Source[]>([]);
  const [cancelled, setCancelled] = useState(false);
  const busy = !!stage;
  const hasDraft = !!draft;
  const browsingPassage = useRef(false);
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState('');
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => active.current?.abort(), []);
  useEffect(() => {
    if (busy || result || error) output.current?.scrollIntoView({ block: 'nearest' });
  }, [busy, result, error, hasDraft, passages]);
  const refresh = useCallback(() => {
    setVision(false);
    setCompatible(false);
    setError('');
    setRetry(n => n + 1);
  }, []);
  useEffect(() => {
    window.addEventListener('nexusmind-models-changed', refresh);
    return () => window.removeEventListener('nexusmind-models-changed', refresh);
  }, [refresh]);
  useEffect(() => {
    const controller = new AbortController();
    setScanError('');
    setScanning(true);
    void fetch(base + query + '&offset=' + offset, { signal: controller.signal })
      .then(readResponse<VisualIndex>).then(data => {
        if (controller.signal.aborted) return;
        const next = data.next_offset;
        if (next !== null && (!Number.isInteger(next) || next <= offset || next >= data.page_count)) {
          throw new Error('扫描返回的页码无效，已保留之前的结果。');
        }
        setIndex(previous => {
          if (!previous) return data;
          // A settings refresh re-reads the current batch of the same immutable PDF.
          if (previous.next_offset === data.next_offset) return {
            ...previous, vision_available: data.vision_available, vision_label: data.vision_label,
            text_available: data.text_available, stream_available: data.stream_available,
          };
          return { ...data, regions: [...previous.regions, ...data.regions], skipped: [...previous.skipped, ...data.skipped] };
        });
        // Publish each batch immediately. Keep the current offset on failure so
        // retry resumes here, and let unmount cancel the in-flight request.
        if (next === null) setScanning(false);
        else setOffset(next);
      }).catch(reason => {
        if (controller.signal.aborted) return;
        setScanError(reason instanceof Error ? reason.message : '图表扫描失败。');
        setScanning(false);
      });
    return () => controller.abort();
  }, [base, query, offset, retry]);

  function choose(region: Region, refining = false) {
    if (!index) return;
    active.current?.abort();
    active.current = null;
    setStage('');
    setPassages([]);
    setDraft('');
    setCancelled(false);
    setAdjusting(false);
    setSelected(region);
    if (!refining && region !== selected) setQuestion('');
    if (region !== selected) setResult(null);
    setError('');
    onPreview({
      id: documentId, filename: index.filename, document_version_id: versionId, version_id: versionId,
      page_index: region.page_index, rects: [region.rect], excerpt: region.label, citation_precision: 'fragment',
      preview_outline: true,
    });
  }

  function stop(message?: string) {
    active.current?.abort();
    active.current = null;
    setStage('');
    setCancelled(!message);
    if (message) setError(message);
  }

  async function submit(mode: Result['mode']) {
    if (!selected || active.current) return;
    const controller = new AbortController();
    active.current = controller;
    browsingPassage.current = false;
    const streaming = mode !== 'extract' && !!index?.stream_available;
    const prompt = mode === 'extract' ? '提取选区文字与数据' : question.trim();
    setStage(mode === 'extract' ? '正在提取选区' : streaming ? '正在连接后端' : '正在等待完整回复');
    setSeconds(0);
    setDraft('');
    setPassages([]);
    setCancelled(false);
    setError('');
    setResult(null);

    // Keep independent deadlines even for older servers and proxies that buffer the stream.
    const started = Date.now();
    let lastText = 0;
    const timer = window.setInterval(() => {
      if (controller.signal.aborted) return;
      const now = Date.now();
      const elapsed = (now - started) / 1000;
      setSeconds(Math.floor(elapsed));
      if (mode === 'extract' && elapsed >= 35) stop('本地提取超时，请缩小选区后重试。');
      else if (!lastText && elapsed >= 55) stop('等待回复超时，请检查网络和模型配置。');
      else if (lastText && now - lastText >= 32000) stop('回答中途超时，已停止等待。');
      else if (elapsed >= 105) stop('解读超时，已停止等待。');
    }, 1000);
    const clear = () => window.clearInterval(timer);
    controller.signal.addEventListener('abort', clear, { once: true });
    try {
      const response = await fetch(base + (streaming ? '/ask/stream' : '/ask'), {
        method: 'POST', signal: controller.signal, headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          version_id: versionId, page_index: selected.page_index, rect: selected.rect, mode, question: prompt,
          ...(mode === 'extract' ? {} : {
            include_context: includeContext, region_label: selected.label.slice(0, 500), kind: selected.kind, compatible,
          }),
        }),
      });
      const terminal = streaming && response.ok
        ? await readVisualStream<Result>(response, event => {
          if (controller.signal.aborted) return;
          if (event.type === 'status' && event.message.trim()) setStage(event.message);
          if (event.type === 'evidence') setPassages(event.sources);
          if (event.type === 'delta' && (lastText || event.text.trim())) {
            if (event.text.trim()) lastText = Date.now();
            setStage('正在生成回答');
            setDraft(previous => previous + event.text);
          }
        })
        : { type: 'done' as const, result: await readResponse<Result>(response) };
      if (controller.signal.aborted) return;
      if (terminal.type === 'error') {
        if (terminal.partial?.answer?.trim() && terminal.partial.source) {
          setResult({ ...terminal.partial, question: prompt, partial: true });
          setDraft('');
        }
        setError(terminal.message || '解读未完成。');
        return;
      }
      const reply = terminal.result;
      if (!reply.answer?.trim() || !reply.source) throw new Error('未返回有效内容或原文位置，请重新框选后重试。');
      setDraft('');
      setPassages([]);
      setResult({ ...reply, question: prompt });
      if (!browsingPassage.current) onPreview({ ...reply.source, preview_outline: true });
    } catch (reason) {
      if (!controller.signal.aborted) setError(reason instanceof TypeError ? '后端连接失败或中断，请检查服务和网络。'
        : reason instanceof Error ? reason.message : '选区解读失败。');
    } finally {
      clear();
      if (active.current === controller) {
        active.current = null;
        setStage('');
      }
    }
  }

  const normalize = (s: string) => s.normalize('NFKC').toLowerCase().replace(/\s+/g, '');
  const term = normalize(keyword);
  const formulaNumber = term.match(/^(?:公式|eq(?:uation)?\.?)\(?((?:[a-z]\.)?\d+(?:[.-]\d+)*[a-z]?)\)?$/)?.[1];
  const matches = index?.regions.filter(item => (!filter || item.kind === filter) &&
    (formulaNumber ? normalize(regionTitle(item)) === '公式' + formulaNumber
      : !term || normalize(regionTitle(item) + ' ' + item.label).includes(term))) ?? [];
  const sendImage = vision && index?.vision_available;
  const suggestCompatible = /HTTP (400|404|422)|没有返回|超时|中断|兼容模式|未在规定时间|未继续输出|总时限/.test(error)
    && !error.startsWith('本地提取');
  return (
    <section aria-label="图表与公式阅读" className="space-y-3 text-sm text-slate-800 dark:text-slate-100">
      {index && (
        <>
          {adjusting && selected && (
            <CropDialog page={selected.page_index + 1} src={base + '/page/' + selected.page_index + query}
              initial={selected.rect} onClose={() => setAdjusting(false)} onSelect={rect => {
                const adjusted = { ...selected, rect };
                setIndex(previous => previous && {
                  ...previous, regions: previous.regions.map(item => item === selected ? adjusted : item),
                });
                choose(adjusted, true);
              }} />
          )}
          <div className="space-y-2">
            <div role="group" aria-label="筛选候选类型" className="flex flex-wrap items-center gap-1">
              {(['', 'figure', 'table', 'formula'] as const).map(kind => (
                <button key={kind} type="button" aria-pressed={filter === kind}
                  onClick={() => setFilter(kind)}
                  className="rounded-md px-1.5 py-1 text-xs text-slate-500 hover:bg-slate-100 aria-pressed:bg-brand-100 aria-pressed:text-brand-700 dark:text-slate-300 dark:hover:bg-slate-700 dark:aria-pressed:bg-brand-900/40 dark:aria-pressed:text-brand-300">
                  {kind ? labels[kind] : '全部'} <span className="tabular-nums">{kind ? index.regions.filter(r => r.kind === kind).length : index.regions.length}</span>
                </button>
              ))}
            </div>
            <input type="search" aria-label="查找图表或公式" placeholder="搜索编号或标题，如 公式 3" value={keyword}
              onChange={event => setKeyword(event.target.value)}
              className="h-8 w-full rounded-lg border border-slate-200 bg-white px-2 text-xs dark:border-slate-600 dark:bg-slate-800" />
            <div role="status" className="text-xs text-slate-500 dark:text-slate-400">
              {scanning && index.next_offset !== null ? '正在扫描' : '已扫描'} {index.next_offset ?? index.page_count} / {index.page_count} 页
            </div>
            <div className="max-h-64 divide-y divide-slate-200 overflow-y-auto dark:divide-slate-700">
              {matches.map(item => (
                <button type="button" key={[item.page_index, item.kind, ...item.rect, item.label].join(':')}
                  aria-pressed={selected === item} onClick={() => choose(item)} title={item.kind === 'formula' ? regionTitle(item) : item.label}
                  className="block w-full rounded-md px-2 py-2 text-left text-xs hover:bg-slate-100 aria-pressed:bg-brand-50 dark:hover:bg-slate-800 dark:aria-pressed:bg-brand-900/30">
                  <span className="flex items-center gap-1.5">
                    <span className="font-semibold text-brand-700 dark:text-brand-300">{regionTitle(item)}</span>
                    <span className="ml-auto tabular-nums text-slate-500 dark:text-slate-400">第 {item.page_index+1} 页</span>
                  </span>
                  {item.kind === 'formula'
                    ? <FormulaPreview item={item} src={base + '/page/' + item.page_index + query} />
                    : <span className="mt-1 line-clamp-2 break-words leading-5">{item.label}</span>}
                </button>
              ))}
              {!matches.length && !scanError && (
                <p className="py-2 text-xs text-gray-500">
                  {scanning ? '正在查找后续页面…' : keyword ? '已扫描的范围内没有匹配结果。' : '当前范围未识别到匹配内容。'}
                </p>
              )}
            </div>
            {!!index.skipped.length && <p className="text-xs text-amber-700">第 {index.skipped.map(p => p+1).join('、')} 页未能自动识别。</p>}
          </div>
        </>
      )}
      {scanning && !index && <p role="status" className="text-xs text-gray-500">正在本地识别图表和公式…</p>}
      {scanError && <p role="alert" className="text-xs text-red-600">{scanError} <button type="button" className={link} onClick={() => setRetry(n => n+1)}>重试</button></p>}
      {selected && (
        <section aria-label="当前对象分析" className="space-y-3 rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold">{regionTitle(selected)} · 第 {selected.page_index+1} 页</span>
            <button type="button" className={link} onClick={() => setAdjusting(true)}>调整范围</button>
          </div>
          <button type="button" className={outline} onClick={() => void submit('extract')} disabled={busy}>本地提取文字和表格</button>
          <div className="relative rounded-lg border border-slate-200 bg-white focus-within:border-brand-500 focus-within:ring-2 focus-within:ring-brand-500/10 dark:border-slate-600 dark:bg-slate-900">
            <textarea aria-label="图表问题" ref={questionBox} value={question}
              onChange={event => setQuestion(event.target.value)}
              onKeyDown={event => {
                if (event.key !== 'Tab' || event.shiftKey || event.ctrlKey || event.metaKey || event.altKey ||
                    event.nativeEvent.isComposing || question || event.repeat) return;
                event.preventDefault();
                setQuestion(suggestions[selected.kind]);
              }}
              className="block w-full resize-y bg-transparent p-2.5 text-sm leading-5 outline-none placeholder:text-slate-400"
              rows={4} maxLength={1200} placeholder={suggestions[selected.kind]} />
            {!question && <button type="button" tabIndex={-1} aria-label="填入示例问题"
              onClick={() => { setQuestion(suggestions[selected.kind]); questionBox.current?.focus(); }}
              className="absolute bottom-2 right-3 flex items-center gap-1 text-[11px] text-slate-500 hover:text-brand-600 dark:text-slate-400">
              <kbd className="rounded border border-slate-200 px-1 font-sans dark:border-slate-600">Tab</kbd> 填入
            </button>}
          </div>
          <fieldset disabled={busy} className="space-y-2 rounded-lg border border-slate-200 p-2.5 text-xs leading-5 dark:border-slate-700">
            <legend className="px-1 font-medium">AI 提问设置</legend>
            {index?.vision_available ? (
              <label className="flex items-center gap-1.5">
                <input type="checkbox" checked={vision} onChange={event => { setVision(event.target.checked); setError(''); }} />
                图像解读{index.vision_label && <span className="break-all text-gray-500 dark:text-gray-400">· {index.vision_label}</span>}
              </label>
            ) : (
              <p className="text-gray-500 dark:text-gray-400">图像解读未启用。请配置官方 DeepSeek Flash 或独立视觉模型。</p>
            )}
            <div className="flex flex-wrap items-center gap-2">
              <ResearchModelSettings controller={models} disabled={busy} compact />
              <button type="button" className={link} disabled={scanning} onClick={refresh}>刷新配置</button>
            </div>
            <label className="flex items-center gap-1.5">
              <input type="checkbox" checked={includeContext} onChange={event => setIncludeContext(event.target.checked)} />
              关联正文
            </label>
            {(compatible || suggestCompatible) &&
              <label className="flex items-center gap-1.5">
                <input type="checkbox" checked={compatible} onChange={event => setCompatible(event.target.checked)} />
                下次提问使用兼容模式（Chat Completions）
              </label>}
            <p className="text-gray-500 dark:text-gray-400">
              {sendImage ? '提问时会将选区截图、提取文字和问题发给上述视觉模型。'
                : '提问时会将选区文字、表格和问题发给主模型，不发送截图。'}
              {includeContext ? '同时会检索本篇论文，将相关正文片段一并发给该模型。' : '只分析当前选区。'}
            </p>
          </fieldset>
          {!sendImage && index?.text_available === false && <p className="text-xs text-amber-700">文字模型未启用，请配置模型{index.vision_available && '或勾选图像解读'}。</p>}
          {!busy && <button type="button" className={action} disabled={!question.trim() || (!sendImage && index?.text_available === false)}
            onClick={() => void submit(sendImage ? 'vision' : 'text')}>提问并定位原文</button>}
          <div ref={output} className="space-y-2">
            {busy && <div className="flex flex-wrap items-center gap-2 rounded-lg bg-brand-50 p-2 text-xs dark:bg-slate-800">
              <span role="status" className="min-w-0 flex-1 text-brand-700 dark:text-brand-300">{stage}</span>
              <span className="tabular-nums">{seconds} 秒</span>
              <button type="button" className={outline} onClick={() => stop()}>取消</button>
            </div>}
            {cancelled && <p role="status" className="text-xs">已取消，可继续提问。</p>}
            {error && <div role="alert" className="text-xs leading-5 text-red-600 dark:text-red-300">
              <p>{error}</p>
              {suggestCompatible && <p>
                {sendImage && !error.includes('文字解读') && '可取消勾选“图像解读”，改用文字解读。'}
                {!includeContext && '可勾选“关联正文”补充原文。'}
                {!compatible && '也可尝试兼容模式。'}
              </p>}
            </div>}
            {passages.length > 0 && <details className="rounded-lg border border-slate-200 p-2 text-xs leading-5 dark:border-slate-700">
              <summary className="cursor-pointer text-brand-700 dark:text-brand-300">已找到 {passages.length} 段相关正文 · 查看原文</summary>
              <p className="my-1 text-slate-500 dark:text-slate-400">检索结果仅供核对，实际引用以完整回答为准。</p>
              <div className="max-h-48 overflow-auto">
                {passages.map((source, i) => (
                  <button type="button" key={source.chunk_id ?? i} onClick={() => {
                    browsingPassage.current = true;
                    onPreview(source);
                  }}
                    className="block w-full rounded-md p-1.5 text-left hover:bg-brand-50 dark:hover:bg-slate-700">
                    <span className="font-medium text-brand-700 dark:text-brand-300">
                      {source.page_index != null && '第 ' + (source.page_index + 1) + ' 页 · '}候选证据 {i + 2}
                    </span>
                    <span className="line-clamp-2 break-words">{source.excerpt}</span>
                  </button>
                ))}
              </div>
            </details>}
            {!busy && (draft || (result?.partial && !result.warning)) && <p className="text-xs text-amber-700 dark:text-amber-300">以下为已收到的部分回答，内容不完整。</p>}
            {draft && <p className="whitespace-pre-wrap break-words rounded-lg bg-gray-50 p-3 leading-6 dark:bg-slate-800">
                {/[0-9]/.test(draft) ? '正在核对读数和出处，完成后显示结果…' : draft}
              </p>}
            {result && <VisualResult result={result} onPreview={onPreview} onSaveNote={result.partial ? undefined : onSaveNote} />}
          </div>
        </section>
      )}
    </section>
  );
}

export default function VisualReading(props: Props) {
  return <Reader key={props.documentId + props.versionId} {...props} />;
}
