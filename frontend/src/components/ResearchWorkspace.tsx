import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import { Button, Input, Modal, Select, Spin, message } from 'antd';
import { Icon } from '@iconify/react';
import { getDocuments, getSourcePdfVersion, type Document, type Source } from '../services/api';
import { type AnalysisMethod, type AnalysisMode, type Analysis, type Draft, type Note, kindNames, runAnalysis } from '../services/research';
import { ReferencePanel, type ReferenceFile } from './ReferenceSources';
import { EvidenceLink, EvidenceList, ExportButtons, ResearchText, type Preview } from './ResearchText';
import ResearchDiscovery from './ResearchDiscovery';
import ResearchNotes from './ResearchNotes';
import { ResearchModelSettings } from './ResearchModelSettings';
import { activeCitations } from '../citationLinks';
import { statusLabel } from '../services/provenance';
import { useResearchModels } from './useResearchModels';
import './research.css';

const AcademicStudio = lazy(() => import('./AcademicStudio'));

const tabs = [
  ['compare', '论文对比', 'solar:chart-square-linear'],
  ['review', '文献综述', 'solar:document-text-linear'],
  ['gaps', '创新点分析', 'solar:lightbulb-bolt-linear'],
  ['graph', '知识图谱', 'solar:share-circle-linear'],
  ['recommendations', '论文推荐', 'solar:compass-linear'],
  ['writing', '学术写作', 'solar:pen-new-square-linear'],
  ['notes', '科研笔记', 'solar:notebook-linear'],
] as const;
type Tab = typeof tabs[number][0];
const initialDimensions = ['研究方法', '数据集', '实验结果', '创新点', '局限性'];
const options = [...initialDimensions, '研究问题', '评价指标', '实验设计', '基线模型', '未来工作'];
const action = { compare: '生成对比表', review: '撰写综述', gaps: '分析创新点' };
const generationNames = { local: '本地中文导读', hybrid: 'AI 分析与本地中文导读', model: 'AI 分析' };
const guidance = {
  compare: '选择 2–6 篇可检索论文，按维度核对各篇的原始证据。',
  review: '围绕研究主题整理文献脉络，生成可编辑、可导出的综述草稿。',
  gaps: '结合方法、实验结果和作者报告的局限，区分论文已有发现与待验证的改进思路。',
};

function shortFilename(filename: string) {
  const chars = Array.from(filename);
  return chars.length > 30 ? chars.slice(0, 18).join('') + '…' + chars.slice(-10).join('') : filename;
}

interface Report extends Analysis {
  papers: { id: string; label: string; title: string; filename: string }[];
  title: string;
  body: string;
  query: string;
  editing: boolean;
}

interface Props {
  active: boolean;
  scope: string[] | null;
  notesRefresh: number;
  libraryRefresh: number;
  onEdit: (draft: Draft | Note) => void;
  onOpen: (doc: Document) => void;
  onLibrary: () => void;
  onSearchOnline: (query: string) => void;
}

function Comparison({ report, onPreview }: { report: Report; onPreview: Preview }) {
  const sources = new Map(report.sources.map(s => [s.citation_number, s]));
  return <div className="rs-table" tabIndex={0} role="region" aria-label="文献对比表，可横向滚动">
    <table style={{ minWidth: 105 + 235 * report.papers.length }}>
      <thead><tr><th scope="col">对比维度</th>{report.papers.map(paper =>
        <th key={paper.id} scope="col" title={paper.title}>{paper.label}</th>)}</tr></thead>
      <tbody>{report.rows.map(row => <tr key={row.dimension}>
        <th scope="row">{row.dimension}</th>
        {report.papers.map(({ id }) => {
          const cell = row.cells.find(c => c.document_id === id);
          const refs = (cell?.citations ?? []).map(n => sources.get(n))
            .filter((s): s is Source => s?.id === id);
          return <td key={id}>
            <p className={refs.length ? '' : 'text-slate-500'}>{cell?.text || '未找到依据'}</p>
            {!!refs.length && <div className="mt-2 flex flex-wrap items-center gap-1">
              {refs.map(s => <EvidenceLink key={s.citation_number} source={s} onPreview={onPreview} showPage />)}
            </div>}
          </td>;
        })}
      </tr>)}</tbody>
    </table>
  </div>;
}

export default function ResearchWorkspace({ active, scope, onOpen, onEdit, onLibrary, onSearchOnline,
  notesRefresh, libraryRefresh }: Props) {
  const [tab, setTab] = useState<Tab>('compare');
  const [writingOpened, setWritingOpened] = useState(false);
  const [writingNote, setWritingNote] = useState<Note>();
  const [docs, setDocs] = useState<Document[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [topic, setTopic] = useState('');
  const [dimensions, setDimensions] = useState(initialDimensions);
  const [reports, setReports] = useState<Partial<Record<AnalysisMode, Report>>>({});
  const [running, setRunning] = useState<AnalysisMode | null>(null);
  const [error, setError] = useState('');
  const [loadError, setLoadError] = useState(false);
  const [loading, setLoading] = useState(true);
  const [reload, setReload] = useState(0);
  const [reference, setReference] = useState<ReferenceFile | null>(null);
  const evidenceId = useRef(0);
  const request = useRef<AbortController | null>(null);
  const pendingSelection = useRef<string[] | null>(null);
  const pane = useRef<HTMLDivElement>(null);
  const mode = tab === 'compare' || tab === 'review' || tab === 'gaps' ? tab : null;
  const report = mode ? reports[mode] : undefined;
  const citations = report && activeCitations(report.body, report.sources);
  const cited = citations?.sources ?? [];
  const edited = !!report && report.body !== report.markdown;
  const models = useResearchModels(active);
  const available = docs.filter(d => d.metadata.searchable);
  const minPapers = tab === 'compare' ? 2 : 1;
  const disabled = !!running || selected.length < minPapers || !dimensions.length || loadError;
  const params = { document_ids: selected, dimensions, topic: topic.trim() };
  const key = JSON.stringify(params);
  const titleFor = (doc: Document) => String(doc.metadata.title || doc.metadata.filename);
  useEffect(() => () => request.current?.abort(), []);
  useEffect(() => {
    if (!scope) return;
    pendingSelection.current = scope;
    setReference(null);
    setTab('compare');
    setReload(r => r + 1);
  }, [scope]);
  useEffect(() => {
    if (!active) return;
    let stopped = false;
    let timer: number | undefined;
    async function load() {
      try {
        const all = await getDocuments();
        if (stopped) return;
        setDocs(all);
        setLoadError(false);
        const ids = new Set(all.filter(d => d.metadata.searchable).map(d => d.id));
        const next = pendingSelection.current;
        if (next) {
          const valid = next.filter(id => ids.has(id)).slice(0, 6);
          if (valid.length !== next.length) message.info('已选取 ' + valid.length + ' 篇可检索文献，每次最多 6 篇。');
          setSelected(valid);
          pendingSelection.current = null;
        } else setSelected(s => s.filter(id => ids.has(id)));
        if (all.some(d => ['queued', 'processing'].includes(d.metadata.status || ''))) {
          timer = window.setTimeout(load, 2500);
        }
      } catch { if (!stopped) setLoadError(true); }
      finally { if (!stopped) setLoading(false); }
    }
    void load();
    return () => { stopped = true; window.clearTimeout(timer); };
  }, [active, reload, libraryRefresh]);
  function changeTab(next: Tab) {
    if (next === 'writing') setWritingOpened(true);
    setTab(next);
    setReference(null);
    pane.current?.scrollTo({ top: 0 });
  }
  function toggle(id: string) {
    if (selected.includes(id)) setSelected(selected.filter(other => other !== id));
    else if (selected.length >= 6) message.info('已选满 6 篇，请先移除一篇。');
    else setSelected([...selected, id]);
  }
  function preview(source: Source, group = cited) {
    const versionId = getSourcePdfVersion(source);
    const related = versionId && group && source.id !== 'attachment'
      ? group.filter(item => item.id === source.id && getSourcePdfVersion(item) === versionId)
      : [source];
    setReference({ id: source.id, filename: source.filename, versionId,
      focusedCitation: source.citation_number, selectionId: ++evidenceId.current,
      sources: related.includes(source) ? related : [source] });
  }
  async function generate(current: AnalysisMode, method: AnalysisMethod) {
    if (request.current) return;
    const controller = new AbortController();
    request.current = controller;
    setRunning(current);
    setError('');
    setReference(null);
    try {
      const model_id = method === 'local' ? undefined : models.current?.id;
      const data = await runAnalysis({ mode: current, ...params, model_id }, controller.signal, method);
      if (controller.signal.aborted) return;
      const papers = selected.map((id, i) => {
        const doc = available.find(d => d.id === id);
        const filename = doc?.metadata.filename || data.sources.find(s => s.id === id)?.filename || id;
        return { id, filename, title: doc ? titleFor(doc) : filename,
          label: '论文 ' + (i + 1) + ' · ' + shortFilename(filename) };
      });
      const subject = params.topic || shortFilename(papers[0].filename) + (papers.length > 1 ? ' 等 ' + papers.length + ' 篇' : '');
      const title = kindNames[current] + ' · ' + subject.slice(0, 160);
      setReports(prev => ({ ...prev, [current]: {
        ...data, papers, title, query: key, body: data.markdown, editing: false,
        generation: data.generation ?? (method === 'local' ? 'local' : undefined),
        compatible_retry: method !== 'local' && data.compatible_retry,
      } }));
    } catch (err) {
      if (method !== 'local' && !controller.signal.aborted) void models.refresh();
      if (!controller.signal.aborted) setError(kindNames[current] + '生成失败。' + (err instanceof Error ? err.message : '请稍后再试。'));
    } finally {
      if (request.current === controller) { request.current = null; setRunning(null); }
    }
  }
  function start(current: AnalysisMode, method: AnalysisMethod = 'model') {
    if (method !== 'local' && !models.current) {
      if (models.models.length) message.info('请先选择分析模型。');
      else models.setVisible(true);
      return;
    }
    if (report && report.body !== report.markdown) {
      Modal.confirm({ title: '重新生成会替换本次编辑', content: '可以先将修改存入科研笔记。',
        okText: '重新生成', cancelText: '取消', onOk: () => { void generate(current, method); } });
    } else void generate(current, method);
  }
  function edit(patch: Partial<Report>) {
    if (!mode || !report) return;
    setReports(previous => ({ ...previous, [mode]: { ...report, ...patch } }));
  }
  return <div className="research flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden md:flex-row">
    <div ref={pane} className="min-h-0 min-w-0 flex-1 overflow-y-auto">
      <div className="mx-auto max-w-[1500px] px-4 py-6 md:px-7">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-xl font-semibold tracking-tight">科研工作台</h2>
          <div className="flex flex-wrap items-center gap-3 text-xs text-slate-500 dark:text-slate-400">
            <button className="rs-text-button" onClick={onLibrary}>返回知识库</button>
            {mode || tab === 'writing' ? <span>可检索 {available.length} 篇</span> :
              <button className="rs-text-button" onClick={() => changeTab('compare')}>去对比 · 已选 {selected.length} 篇 →</button>}
          </div>
        </div>
        <nav aria-label="科研工具" className="rs-tabs">
          {tabs.map(([id, label, icon]) => <button type="button" key={id}
            aria-current={tab === id ? 'page' : undefined} onClick={() => changeTab(id)}>
            <Icon icon={icon} className="text-base" />{label}
          </button>)}
        </nav>
        {loadError && <p role="alert" className="mb-4">无法加载论文列表。<Button onClick={() => setReload(r => r + 1)}>重试</Button></p>}
        {running && <div role="status" className="rs-progress">
          <Spin size="small" /> 正在检索原文并生成{kindNames[running]}，可切换工具继续阅读。
          <Button size="small" onClick={() => request.current?.abort()}>停止等待</Button>
        </div>}
        {mode && error && <p role="alert" className="my-3 text-sm text-red-600">{error}</p>}
        {mode && <>
          <section aria-label="分析设置" className="rs-surface">
            <p className="mb-4 text-sm text-slate-600 dark:text-slate-300">{guidance[mode]}</p>
            <div className="rs-fields">
              <label htmlFor="rs-papers">研究文献</label>
              <Select id="rs-papers" mode="multiple" maxCount={6} allowClear loading={loading}
                className="w-full" placeholder="搜索论文标题或文件名，最多 6 篇" optionFilterProp="label"
                value={selected} onChange={setSelected} disabled={!!running}
                labelRender={({ value, label }) => {
                  const doc = available.find(d => d.id === value);
                  return doc ? <span title={titleFor(doc)}>{shortFilename(doc.metadata.filename)}</span> : label;
                }}
                options={available.map(d => ({ value: d.id, label: titleFor(d) +
                  (d.metadata.title && titleFor(d) !== d.metadata.filename ? ' · ' + d.metadata.filename : '') }))} />
              <label htmlFor="rs-topic">研究主题</label>
              <Input id="rs-topic" value={topic} onChange={e => setTopic(e.target.value)} disabled={!!running}
                allowClear maxLength={300} placeholder="可选，例如工作记忆模型如何降低主动辅助的打扰频率" />
              <label htmlFor="rs-dimensions">分析维度</label>
              <Select id="rs-dimensions" className="w-full" mode="tags" maxCount={6}
                placeholder="选择或输入自定义维度，按回车添加" tokenSeparators={['，', ',']} value={dimensions}
                options={options.map(value => ({ value, label: value }))} disabled={!!running}
                onChange={items => setDimensions(Array.from(new Set(items.map((s: string) => s.trim()).filter(Boolean))))} />
              <ResearchModelSettings controller={models} disabled={!!running} />
            </div>
            <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
              <span className="text-xs text-slate-500 dark:text-slate-400">
                {!loading && available.length < minPapers
                  ? <button className="rs-text-button" onClick={onLibrary}>请先在知识库中上传至少 {minPapers} 篇可检索的文献 →</button>
                  : '已选 ' + selected.length + ' 篇 · 最多 6 个维度，可输入自定义维度'}
              </span>
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs text-slate-500 dark:text-slate-400">本地导读不向云端发送材料，不产生 API 费用。</span>
                <Button disabled={disabled} onClick={() => start(mode, 'local')}>本地中文导读</Button>
                <Button type="primary" disabled={disabled || models.loading} onClick={() => start(mode)}>AI {action[mode]}</Button>
              </div>
            </div>
          </section>
          {report && <section className="rs-surface mt-5" aria-label={kindNames[mode] + '结果'}>
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <h3 className="min-w-0 flex-1 basis-52 break-words text-base font-semibold"
                title={report.papers.map(paper => paper.filename).join('\n')}>
                {report.title}
                {report.generation && <span className="rs-tag ml-2 align-middle font-medium">{generationNames[report.generation]}
                  {report.generation !== 'local' && report.model_label && ' · ' + report.model_label}</span>}
              </h3>
              <div className="flex flex-wrap gap-2">
                {mode !== 'compare' && <Button size="small" disabled={running === mode}
                  onClick={() => edit({ editing: !report.editing })}>{report.editing ? '预览' : '编辑'}</Button>}
                <Button size="small" type="primary" disabled={!report.body.trim()} onClick={() => onEdit({
                  title: report.title, kind: mode, body: report.body, sources: report.sources,
                  generation: report.generation, warnings: report.warnings, edited,
                })}>存入笔记</Button>
                <ExportButtons {...report} sources={cited} edited={edited} />
              </div>
            </div>
            {report.query !== key && <p className="rs-warning">设置已更改，下面仍是上一次生成的结果。</p>}
            <p className="mb-2 text-xs text-slate-500 dark:text-slate-400">
              已引用 {new Set(cited.map(source => source.id)).size} / {report.papers.length} 篇论文，共 {cited.length} 处原文。{statusLabel({generation: report.generation, edited}, cited.length > 0)}。
            </p>
            {citations?.error && <p role="alert" className="rs-warning">{citations.error}</p>}
            {report.warnings.map((warning, i) => <p key={i} className="rs-warning">{warning}</p>)}
            {report.compatible_retry && report.query === key && <div className="mb-3 flex flex-wrap items-center gap-2">
              <Button size="small" disabled={!!running} onClick={() => start(mode, 'compatible')}>精简材料重新生成</Button>
              <span className="text-xs text-slate-500 dark:text-slate-400">保留已选型号，用 Chat Completions 兼容模式精简材料后再请求一次，可能产生费用。</span>
            </div>}
            {mode === 'compare' ? <Comparison report={report} onPreview={preview} />
              : report.editing ? <>
                <Input.TextArea aria-label="编辑分析结果" value={report.body} autoSize={{ minRows: 12, maxRows: 30 }}
                  maxLength={100000} onChange={e => edit({ body: e.target.value })} />
                <p className="mt-2 text-xs text-slate-500">保留原有引用编号，修改后请核对原文。存入笔记后可长期保留。</p>
              </> : <ResearchText body={report.body} sources={cited} onPreview={preview} />}
            {report.papers.map(paper => <EvidenceList key={paper.id} paper={paper}
              sources={cited.filter(source => source.id === paper.id)} onPreview={preview} />)}
          </section>}
        </>}
        {(tab === 'graph' || tab === 'recommendations') && active &&
          <ResearchDiscovery libraryRefresh={libraryRefresh} library={available} mode={tab} selectedIds={selected} onSelect={toggle}
            onAnalyze={(next, ids, subject) => {
              setSelected(ids);
              if (subject !== undefined) setTopic(subject.slice(0, 300));
              changeTab(next);
            }}
            onPreview={preview} onSearchOnline={onSearchOnline}
            onOpen={id => {
              const doc = docs.find(d => d.id === id);
              if (doc) onOpen(doc);
              else { message.info('文献列表正在更新，请稍后再试。'); setReload(r => r + 1); }
            }} />}
        {writingOpened && <div hidden={tab !== 'writing'}>
          <Suspense fallback={<Spin />}>
            <AcademicStudio docs={docs} selected={selected} onSelect={setSelected} topic={topic} onTopic={setTopic}
              models={models} onEdit={onEdit} onPreview={preview} active={active && tab === 'writing'}
              note={writingNote} onClosePreview={() => setReference(null)} />
          </Suspense>
        </div>}
        {tab === 'notes' && active && <ResearchNotes onEdit={onEdit} onPreview={preview} refresh={notesRefresh}
          onWrite={note => { setWritingNote({ ...note }); changeTab('writing'); }} />}
      </div>
    </div>
    {active && reference && <ReferencePanel file={reference} onClose={() => setReference(null)} />}
  </div>;
}
