import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import { Button, Checkbox, Dropdown, Input, Modal, Popconfirm, Select, Spin, message } from 'antd';
import { Icon } from '@iconify/react';
import type { Document, Source } from '../services/api';
import { writeSection, type WritingMode, type WritingResult } from '../services/academic';
import { exportResearch, type Draft, type Note } from '../services/research';
import { provenance, statusLabel } from '../services/provenance';
import { activeCitations } from '../citationLinks';
import type { useResearchModels } from './useResearchModels';
import { ModelSettingsDialog } from './ResearchModelSettings';
import { EvidenceList, ResearchText } from './ResearchText';
import { appendSection, bibliography, bibtex, chapterTarget, citedText, downloadText, latex, matchingSection, replaceSection, withReferences, type Manuscript } from './manuscript';
import ArchitectureFigure from './ArchitectureFigure';
import { layoutArchitecture, tikzSource, type Architecture } from './architectureLayout';
import { arrangeDiagram } from './diagramEngine';
import { diagramSpec, mermaidSource } from './paperDiagram';
import { figureMarkdown, type manuscriptFigures } from './manuscriptFigures';
import './academic-studio.css';

const ExperimentLab = lazy(() => import('./ExperimentLab'));
const modes = {
  outline: '论文大纲', abstract: '摘要', introduction: '引言', related: '相关工作',
  methods: '研究方法', experiment: '实验设计', results: '结果与讨论', conclusion: '结论与展望',
  translate: '学术翻译', polish: '学术润色', diagram: '架构图',
};
const prompts = {
  outline: '写下研究问题、你的方法和计划验证的假设。',
  abstract: '填写研究目的、方法、已取得的结果与局限。未测量的结果请留空。',
  introduction: '描述研究背景、现有工作不足与预期贡献。',
  related: '填写想对比的技术路线、研究分歧或评价指标。',
  methods: '填写研究目标、输入输出、关键步骤、参数及其选择依据。',
  experiment: '填写待验证的假设、数据与划分、对照组、评价指标及实验流程。',
  results: '粘贴本研究的实测数据，注明实验条件、指标单位和基线。未测项目请留空。',
  conclusion: '填写研究问题、已验证的发现、适用条件、局限与后续计划。',
  translate: '粘贴要翻译的原文，或从右侧带入当前文稿。',
  polish: '粘贴要润色的段落，或从右侧带入当前文稿。',
  diagram: '描述各模块及连接关系，或用 → 分隔模块。',
};
type Props = {
  docs: Document[];
  selected: string[];
  onSelect: (ids: string[]) => void;
  topic: string;
  onTopic: (topic: string) => void;
  models: ReturnType<typeof useResearchModels>;
  onEdit: (draft: Draft) => void;
  onPreview: (source: Source, group: Source[]) => void;
  active: boolean;
  note?: Note;
  onClosePreview: () => void;
};
type PaperDraft = Manuscript & { title: string; outline?: string; previewFirst?: boolean };
const empty: PaperDraft = { title: '', body: '', sources: [], generation: 'manual' };
const taskItems = Object.entries(modes).filter(([key]) => key !== 'diagram');
const tasks = { paper: '论文写作', experiment: '实验可视化', diagram: '架构图' } as const;
type Page = keyof typeof tasks;
type Suggestion = WritingResult & { title: string; label: string; section?: boolean; outline?: string };
const isChapter = (mode: WritingMode) => !['outline', 'translate', 'polish', 'diagram'].includes(mode);
type Diagram = { graph: Architecture; warnings: string[];
  target?: { start:number; end:number; body:string } };
const describe = (err: unknown) => err instanceof Error ? err.message : '操作未完成，请重试。';

export default function AcademicStudio({ docs, selected, onSelect, topic, onTopic, models, onEdit, onPreview,
  note, active, onClosePreview }: Props) {
  const [page, setPage] = useState<Page>('paper');
  const [experimentOpened, setExperimentOpened] = useState(false);
  const [task, setTask] = useState<WritingMode>('outline');
  const [language, setLanguage] = useState<'zh' | 'en'>('zh');
  const [material, setMaterial] = useState('');
  const [original, setOriginal] = useState<Manuscript>(empty);
  const [format, setFormat] = useState<'mermaid' | 'tikz'>('mermaid');
  const [description, setDescription] = useState('');
  const [diagram, setDiagram] = useState<Diagram>();
  const [diagramKey, setDiagramKey] = useState(0);
  const script = diagram ? (format === 'tikz' ? tikzSource(diagram.graph) : mermaidSource(diagram.graph)) : '';
  const [draft, setDraft] = useState(empty);
  const [previous, setPrevious] = useState<PaperDraft>();
  const [suggestion, setSuggestion] = useState<Suggestion>();
  const [editing, setEditing] = useState(false);
  const [pending, setPending] = useState('');
  const [error, setError] = useState('');
  const [exporting, setExporting] = useState(false);
  const [origin, setOrigin] = useState('');
  const controller = useRef<AbortController | null>(null);
  const lastNote = useRef<Note>();
  const panel = useRef<HTMLDivElement>(null);
  const output = useRef<HTMLElement>(null);
  const isDiagram = page === 'diagram';
  const mode = isDiagram ? 'diagram' : task;
  const rewrite = mode === 'translate' || mode === 'polish';
  const busy = !!pending;
  const hasBody = !!draft.body.trim();
  const title = draft.title.trim() || '未命名文稿';
  const available = docs.filter(d => d.metadata.searchable);
  const target = isChapter(mode) ? chapterTarget(draft, modes[mode]) : undefined;
  const replaceable = suggestion?.section && matchingSection(draft, suggestion);
  const activeRefs = activeCitations(draft.body, draft.sources);
  const paperRefs = bibliography(docs, activeRefs.sources);

  useEffect(() => () => controller.current?.abort(), []);
  useEffect(() => {
    if (!note || note === lastNote.current) return;
    lastNote.current = note;
    const open = () => {
      controller.current?.abort();
      setDraft({ title: note.title, body: note.body, sources: note.sources, ...provenance(note) });
      setPrevious(undefined);
      setOrigin('笔记副本');
      setPage('paper');
      setTask('outline');
      setEditing(false);
      setError('');
      setSuggestion(undefined);
      setMaterial('');
      setOriginal(empty);
      onTopic(note.title);
      onSelect([...new Set(note.sources.map(s => s.id))].filter(id => available.some(d => d.id === id)).slice(0, 6));
    };
    if (hasBody || suggestion || draft.title || material || original.body || busy) {
      Modal.confirm({ title: '打开笔记副本？', content: '将替换当前写作区的内容。已保存的笔记会保留。',
        okText: '打开副本', cancelText: '保留当前内容', onOk: open });
    } else open();
  }, [note, available, onSelect, onTopic, hasBody, suggestion, draft.title, material, original.body, busy]);

  function switchTo(next: Page) {
    setPage(next);
    if (next === 'experiment') setExperimentOpened(true);
    setError('');
    onClosePreview();
    panel.current?.scrollIntoView({ block: 'nearest' });
  }
  function bringIntoView(chapter?: string) {
    window.requestAnimationFrame(() => {
      const node = output.current;
      if (chapter && node) {
        const heading = Array.from(node.querySelectorAll<HTMLElement>('.aw-copy :is(h1,h2,h3,h4,h5,h6)'))
          .find(h => h.textContent?.trim() === chapter);
        if (heading) {
          heading.scrollIntoView({ block: 'center' });
          heading.classList.add('aw-filled');
          return;
        }
      }
      if (node && (node.getBoundingClientRect().top < 0 || node.getBoundingClientRect().top > window.innerHeight * .55)) {
        node.scrollIntoView({ block: 'start' });
      }
    });
  }
  function adopt(part: Suggestion, action: 'replace' | 'append' | 'section') {
    try {
      const chapter = action === 'section' ? matchingSection(draft, part)?.label : undefined;
      const content = action === 'section' ? replaceSection(draft, part)
        : action === 'append' ? appendSection(draft, part)
          : { body: part.body, sources: part.sources, ...provenance(part) };
      const outline = action === 'replace' ? part.outline : draft.outline;
      setPrevious(hasBody ? draft : undefined);
      setDraft({ ...draft, ...content, outline, title: draft.title.trim() || part.title });
      setOrigin(part.label);
      setSuggestion(undefined);
      setEditing(false);
      setError('');
      onClosePreview();
      if (chapter) message.success('已填入「' + chapter + '」，可在文稿顶部撤销合并。');
      bringIntoView(chapter);
    } catch (e) {
      setSuggestion(part);
      setError(describe(e));
      bringIntoView();
    }
  }
  function insert(body: string) {
    try {
      const content = appendSection(draft, { body, sources: [],
        generation: isDiagram ? 'diagram' : 'experiment',
        warnings: isDiagram ? diagram?.warnings : ['请核实实验数据的来源、指标方向与单位。'] });
      setPrevious(draft);
      setDraft({ ...draft, ...content, title: draft.title || topic.slice(0, 180) || (isDiagram ? '模型架构' : '实验结果') });
      setOrigin('已插入' + (isDiagram ? '架构图' : '实验结果'));
      setEditing(false);
      switchTo('paper');
      window.requestAnimationFrame(() => {
        const figure = isDiagram && output.current?.querySelectorAll('.aw-copy .aw-paper-figure');
        if (figure && figure.length) figure[figure.length - 1].scrollIntoView({ block: 'center' });
        else panel.current?.scrollIntoView({ block: 'start' });
      });
      message.success(isDiagram ? '架构图已插入文稿末尾，点击图形可放大。' : '已追加到文稿末尾。');
    } catch (e) { message.error(describe(e)); }
  }
  function editFigure(figure: ReturnType<typeof manuscriptFigures>[number]) {
    const open = async () => {
      try {
        const graph = figure.graph.direction ? figure.graph : await arrangeDiagram(diagramSpec(figure.graph),'auto','double');
        setDiagram({ graph, warnings:[], target:{start:figure.start,end:figure.end,body:draft.body} });
        setDiagramKey(v=>v+1);
        switchTo('diagram');
      } catch (err) { message.error(describe(err)); }
    };
    if (diagram && figureMarkdown(diagram.graph) !== figureMarkdown(figure.graph)) {
      Modal.confirm({title:'在架构图编辑器打开这张图？',content:'会替换绘图区中的图，文稿内容保留。',okText:'打开',cancelText:'取消',onOk: open});
    } else void open();
  }
  function putFigure() {
    if (!diagram) return;
    const code = figureMarkdown(diagram.graph);
    const t=diagram.target;
    if (!t) {
      insert(code + '\n\n' + (language === 'en'
        ? 'Schematic based on the provided description. Check against the original source.'
        : '按描述生成的示意图，需与原文核对。'));
      return;
    }
    if (t.body!==draft.body) {message.warning('文稿已有变化，请重新打开原图，或选择追加为新图。');return}
    const body=draft.body.slice(0,t.start)+code+draft.body.slice(t.end);
    if (body.length>100000) {message.warning('文稿超过 10 万字，请精简后重试。');return}
    setPrevious(draft);
    setDraft({...draft,body,edited:true,warnings:[...new Set([...(draft.warnings || []), ...diagram.warnings])]});
    setDiagram({...diagram,target:{start:t.start,end:t.start+code.length,body}});
    setOrigin('已更新架构图');
    setEditing(false);
    switchTo('paper');
    message.success('已在原位置更新架构图。');
  }
  function pickTask(next: WritingMode) {
    setTask(next);
    setError('');
    if (next === 'translate') setLanguage('en');
  }
  async function generate(local: boolean) {
    if (controller.current || (local && isDiagram)) return;
    const text = (isDiagram ? description : rewrite ? original.body : material).trim();
    if (rewrite && !text) { setError('请先输入原文，或点击「带入文稿」。'); return; }
    if (isDiagram && !text) { setError('请先填写架构描述，或使用示例。'); return; }
    if (!isDiagram && !rewrite && !topic.trim() && !text && !selected.length) {
      setError('请输入研究主题、填写素材或选择论文。'); return;
    }
    if (!local && !models.current) {
      if (models.models.length) setError('请选择一个已配置的模型。');
      else models.setVisible(true);
      return;
    }
    const request = new AbortController();
    controller.current = request;
    setError('');
    onClosePreview();
    setPending(local ? '正在整理本地素材' : 'AI 正在生成' + modes[mode]);
    let expired = false;
    const timeout = window.setTimeout(() => { expired = true; request.abort(); }, 165000);
    try {
      const fromText = rewrite ? citedText(original).sources : [];
      const response = await writeSection({
        mode, language, text, local, diagram_format: format, model_id: local ? undefined : models.current?.id,
        topic: rewrite || isDiagram ? '' : topic.trim(), document_ids: rewrite || isDiagram ? [] : selected,
      }, request.signal);
      if (request.signal.aborted) return;
      if (!response.body?.trim()) throw new Error('生成内容为空，请补充材料后重试。');
      if (isDiagram) {
        if (response.generation !== 'model') throw new Error('未收到 AI 架构图，请检查模型配置后重试。');
        setPending('正在排版架构图');
        const spec = response.architecture ?? diagramSpec(layoutArchitecture(response.body));
        const graph = await arrangeDiagram(spec,'auto','double');
        if (request.signal.aborted) return;
        setDiagram({ graph, warnings: response.warnings });
        setDiagramKey(v=>v+1);
        bringIntoView();
        return;
      }
      const part = { ...response, section: isChapter(mode), outline: mode === 'outline' ? response.body : undefined,
        sources: citedText({ body: response.body, sources: rewrite ? fromText : response.sources }).sources,
        warnings: [...new Set([...(rewrite ? original.warnings || [] : []), ...response.warnings])],
        title: (topic.trim() || modes[mode]).slice(0, 180),
        label: (response.generation === 'local' ? '本地模板' : 'AI 初稿') + ' · ' + modes[mode] };
      if (!hasBody) adopt(part, 'replace');
      else if (!draft.previewFirst && target?.untouched && matchingSection(draft, part)?.start === target.start) adopt(part, 'section');
      else { setSuggestion(part); bringIntoView(); }
    } catch (err) {
      if (expired) setError('本次等待已超时，原稿已保留。可缩短输入或检查模型连接。');
      else if (!request.signal.aborted) setError(describe(err));
    } finally {
      window.clearTimeout(timeout);
      controller.current = null;
      setPending('');
    }
  }

  async function download(key: string) {
    setExporting(true);
    try {
      const content = citedText(draft);
      const refs = bibliography(docs, content.sources);
      const filename = title.slice(0, 100);
      if (key === 'bib') {
        if (!refs.length) throw new Error('文稿尚未引用知识库原文。');
        downloadText(filename + '.bib', bibtex(refs, content));
      } else if (key === 'tex') downloadText(filename + '.tex', latex(title, content, refs));
      else await exportResearch(title, withReferences(content.body, refs), content.sources, key === 'md' ? 'md' : 'docx', content);
    } catch (err) { message.error(describe(err)); }
    finally { setExporting(false); }
  }
  function save() {
    try { onEdit({ ...citedText(draft), title, kind: 'writing', tags: ['学术写作'] }); }
    catch (err) { message.error(describe(err)); }
  }
  function resultPreview(part: Manuscript) {
    const sources = part === draft ? activeRefs.sources : part.sources;
    const preview = (source: Source) => onPreview(source, sources);
    return <>
      <ResearchText body={part.body} sources={sources} onPreview={preview} onEditFigure={part===draft && !busy ? editFigure : undefined} />
      <EvidenceList sources={sources} onPreview={preview} />
    </>;
  }

  const inputText = isDiagram ? description : rewrite ? original.body : material;
  const canGenerate = !busy && !(suggestion && !isDiagram);
  return <div className="aw" ref={panel}>
    <div className="aw-nav">
      <div className="aw-switch" aria-label="学术写作工具">
        {(Object.keys(tasks) as Page[]).map(key => <button type="button" key={key}
          aria-pressed={page === key} disabled={busy} onClick={() => switchTo(key)}>
          <Icon icon={'solar:' + ({paper: 'document-add', experiment: 'chart-2', diagram: 'diagram-up'}[key]) + '-linear'} />
          {tasks[key]}</button>)}
      </div>
      <span className="aw-fine">{page === 'experiment' ? '数据在本机解析和绘制' : '草稿保留在本页，离开前请存入笔记'}</span>
    </div>
    {experimentOpened && <div hidden={page !== 'experiment'}>
      <Suspense fallback={<Spin />}><ExperimentLab onInsert={insert} /></Suspense>
    </div>}
    {page !== 'experiment' && <div className="aw-layout">
      <section className="rs-surface aw-controls" aria-label="写作设置">
        {!isDiagram ? <>
          <div className="aw-group">
            <h3>写作任务</h3>
            <div className="aw-task">
              {taskItems.map(([key, label]) => <button type="button" key={key} disabled={busy}
                aria-pressed={key === task} onClick={() => pickTask(key as WritingMode)}>{label}</button>)}
            </div>
          </div>
          {!rewrite && <>
            <div className="aw-group">
              <label htmlFor="aw-topic">研究主题</label>
              <Input id="aw-topic" value={topic} maxLength={300} allowClear disabled={busy}
                placeholder="例如，多模态意图识别中的语义冲突" onChange={e => onTopic(e.target.value)} />
            </div>
            <div className="aw-group">
              <div className="aw-between"><label htmlFor="aw-papers">参考文献</label>
                <span className="aw-fine">可选 · {selected.length} / 6</span></div>
              <Select id="aw-papers" mode="multiple" maxCount={6} maxTagCount={3} maxTagTextLength={21} allowClear
                value={selected} onChange={onSelect} disabled={busy} optionFilterProp="label"
                placeholder="从知识库选择论文" notFoundContent="没有可检索的论文"
                options={available.map(d => ({ value: d.id, label: d.metadata.filename + (d.metadata.title ? ' · ' + d.metadata.title : '') }))} />
            </div>
          </>}
        </> : <div className="aw-group">
          <h3>架构图格式</h3>
          <div className="aw-task aw-half">{(['mermaid','tikz'] as const).map(k => <button type="button" key={k}
            aria-pressed={k === format} disabled={busy} onClick={() => setFormat(k)}>
            {k === 'mermaid' ? 'Mermaid' : 'TikZ'}</button>)}</div>
        </div>}
        <div className="aw-group">
          <div className="aw-between">
            <label htmlFor="aw-input">{isDiagram ? '架构描述' : rewrite ? '待处理原文' : '写作素材'}</label>
            {rewrite ? <button type="button" className="rs-text-button" disabled={busy || !hasBody}
              onClick={() => draft.body.length > 20000 ? message.info('正文超过 2 万字，请分段粘贴。') : setOriginal(draft)}>带入文稿</button>
              : isDiagram ? <button type="button" className="rs-text-button" disabled={busy}
                onClick={() => setDescription([
                  '城市交通流预测，分为三个阶段。以下阶段标题无需画成模块。',
                  '输入与编码：历史车流 → 时序卷积，路网邻接矩阵 → 图卷积。两个分支并行。',
                  '时空建模：两个编码结果汇入时空融合，融合结果送入时间注意力，同时跳连至残差相加。时间注意力的输出也接入残差相加。',
                  '流量预测：残差相加 → 线性回归头 → 未来车流。',
                ].join('\n'))}>填入示例</button>
              : <span className="aw-fine">可选</span>}
          </div>
          <Input.TextArea id="aw-input" rows={isDiagram || rewrite ? 9 : 4} maxLength={20000}
            showCount value={inputText} placeholder={prompts[mode]} disabled={busy}
            onChange={e => isDiagram ? setDescription(e.target.value) : rewrite
              ? setOriginal({ ...original, body: e.target.value }) : setMaterial(e.target.value)} />
        </div>
        <div className="aw-between">
          <label htmlFor="aw-lang">{rewrite ? '目标语言' : '输出语言'}</label>
          <Select id="aw-lang" disabled={busy} value={language} onChange={setLanguage}
            options={[{ value: 'zh', label: '简体中文' }, { value: 'en', label: '学术英语' }]} />
        </div>
        <div className="aw-group aw-model">
          <div className="aw-between">
            <label htmlFor="aw-model">{isDiagram ? '绘图模型' : '写作模型'}</label>
            <button type="button" className="rs-text-button" onClick={() => models.setVisible(true)} disabled={busy}>配置模型</button>
          </div>
          <Select id="aw-model" loading={models.loading} disabled={busy || !models.models.length}
            value={models.current?.id} onChange={models.select}
            placeholder={models.error ? '无法读取模型列表' : models.models.length ? '请选择模型' : '点击「配置模型」启用 AI'}
            options={models.models.map(m => ({ value: m.id, label: m.label }))} />
          <p className="aw-fine">点击 AI 生成会将{rewrite ? '输入的原文' : isDiagram ? '架构描述' : '主题、素材及所选论文的相关片段'}发送到所选模型。{!rewrite && !isDiagram && '本地模板不使用模型。'}</p>
          {isDiagram && <p className="aw-fine">绘图仅依据描述，不读取论文。可用 A → B → C 指定顺序，用分号或换行分隔多条链，并为每个模块指定唯一名称。</p>}
        </div>
        {mode === 'results' && !suggestion && <p className="aw-fine">实测结果请填入写作素材。实验可视化中的数据不会自动发送给模型。</p>}
        {target && !suggestion && (target.untouched ?
          <Checkbox checked={!draft.previewFirst} disabled={busy} onChange={e => setDraft({ ...draft, previewFirst: !e.target.checked })}>
            生成后直接填入「{target.label}」
          </Checkbox> :
          <p className="aw-fine">「{target.label}」已有正文，生成后先预览，再选择是否替换。</p>)}
        {busy ? <div className="aw-between" role="status"><Spin size="small" />{pending}
          <Button size="small" onClick={() => controller.current?.abort()}>停止等待</Button></div> :
          <div className="aw-actions">
            {!rewrite && !isDiagram && <Button disabled={!canGenerate} onClick={() => void generate(true)}>本地模板</Button>}
            <Button type="primary" disabled={!canGenerate || models.loading} onClick={() => void generate(false)}>
              {rewrite ? mode === 'translate' ? 'AI 翻译' : 'AI 润色' : 'AI 生成' + modes[mode]}</Button>
          </div>}
        {error && <p role="alert" className="rs-warning">{error}</p>}
        {suggestion && !isDiagram && <p className="aw-fine">请先处理新生成的段落，再继续写作。</p>}
      </section>

      <section ref={output} className="rs-surface aw-output" aria-label={isDiagram ? '架构图脚本' : '我的文稿'}>
        {isDiagram ? <>
          <div className="aw-between aw-head">
            <h3>架构图{diagram && <span className="rs-tag ml-2">{format === 'mermaid' ? 'Mermaid' : 'TikZ'} · {diagram.target?'文稿插图':'按描述生成的示意图'}</span>}</h3>
            {diagram && <div className="aw-row">
              <Button size="small" type="primary" disabled={busy}
                onClick={putFigure}>{diagram.target?'更新文稿原图':'插图到文稿'}</Button>
              {diagram.target && <Button size="small" disabled={busy} onClick={()=>insert(figureMarkdown(diagram.graph))}>追加为新图</Button>}
              <Button size="small" onClick={() => downloadText('architecture.' +
                (format === 'mermaid' ? 'mmd' : 'tex'), format === 'mermaid' ? mermaidSource(diagram.graph,true) : script)}>下载脚本</Button>
            </div>}
          </div>
          {diagram ? <>
            {diagram.warnings.map(w => <p className="rs-warning" key={w}>{w}</p>)}
            <ArchitectureFigure key={diagramKey} graph={diagram.graph} disabled={busy}
              onChange={graph=>setDiagram({...diagram, graph,
                warnings:[...new Set([...diagram.warnings, '图形已编辑或重排。请在导出前核对模块及连线方向。'])]})} />
            <details className="nm-source"><summary>查看图形源码</summary>
            <div className="aw-between"><h3>图形源码</h3>
              <Button size="small" onClick={() => void navigator.clipboard.writeText(script)
                .then(() => message.success('已复制')).catch(() => message.info('请在下方手动选择源码复制。'))}>复制代码</Button>
            </div>
            <pre className="aw-code">{script}</pre>
            <p className="aw-fine">脚本保留模块与连线，{format === 'tikz' ? '可用 XeLaTeX 编译。' : '使用 Mermaid 自带排版。'}要保留图形样式，请导出 SVG 或直接插入文稿。</p></details>
          </> : <div className="aw-blank">
            <Icon icon="solar:diagram-up-linear" /><h3>用模块描述生成架构图</h3>
            <p>写清各模块的输入、并行分支和汇合位置，点击「AI 生成架构图」。最多支持 32 个模块、64 条连线。生成后可编辑和导出。</p>
          </div>}
        </> : <>
          <div className="aw-between aw-head">
            <div className="aw-row"><h3>我的文稿</h3>{origin && <span className="rs-tag">{origin}</span>}</div>
            <div className="aw-row">
              {previous && <Popconfirm title="回到上一次插入或替换前？" okText="撤销" cancelText="取消"
                onConfirm={() => { setDraft(previous); setPrevious(undefined); setOrigin(''); onClosePreview(); }}>
                <Button size="small" disabled={busy}>撤销合并</Button>
              </Popconfirm>}
              <Button size="small" disabled={busy} onClick={() => setEditing(!editing)}>{editing ? '预览' : '编辑'}</Button>
              <Button size="small" type="primary" disabled={!hasBody} onClick={save}>存入笔记</Button>
              <Dropdown trigger={['click']} menu={{ items: [
                { key: 'docx', label: 'Word 文档 (.docx)' }, { key: 'md', label: 'Markdown (.md)' },
                { key: 'tex', label: 'LaTeX 文稿 (.tex)' }, { key: 'bib', label: 'BibTeX 参考文献 (.bib)', disabled: !paperRefs.length },
              ], onClick: ({key}) => void download(key) }}>
                <Button size="small" loading={exporting} disabled={!hasBody}>导出 ▾</Button>
              </Dropdown>
            </div>
          </div>
          {suggestion && <section className="aw-suggestion" aria-label="新生成段落">
            <div className="aw-between mb-3"><strong>{suggestion.label}</strong>
              <div className="aw-row">
                <Button size="small" onClick={() => { setSuggestion(undefined); onClosePreview(); }}>放弃</Button>
                <Popconfirm title="用本次结果替换整篇文稿？" okText="替换" cancelText="取消" onConfirm={() => adopt(suggestion, 'replace')}>
                  <Button size="small">替换全文</Button>
                </Popconfirm>
                <Button size="small" type={replaceable ? 'default' : 'primary'} onClick={() => adopt(suggestion, 'append')}>追加到文稿</Button>
                {replaceable && <Popconfirm title={'只替换「' + replaceable.label + '」正文？'}
                  description="会覆盖该标题下的正文，保留标题、子章节和其他章节。" okText="替换正文" cancelText="取消"
                  onConfirm={() => adopt(suggestion, 'section')}>
                  <Button size="small" type="primary">替换「{replaceable.label}」</Button>
                </Popconfirm>}
              </div>
            </div>
            {suggestion.section && !replaceable && <p className="aw-fine">未找到唯一对应章节，已保留原稿。可在文稿中编辑标题后再替换。</p>}
            {suggestion.warnings.map(w => <p className="rs-warning" key={w}>{w}</p>)}
            <div className="aw-suggestion-body">{resultPreview(suggestion)}</div>
          </section>}
          {hasBody && <p className="aw-fine">{statusLabel(draft, !!activeRefs.sources.length)}</p>}
          {draft.warnings?.map(w => <p key={w} className="rs-warning">{w}</p>)}
          {activeRefs.error && <p role="alert" className="rs-warning">{activeRefs.error}</p>}
          <Input aria-label="文稿标题" className="aw-title" variant="borderless" value={draft.title} disabled={busy}
            maxLength={180} placeholder="未命名文稿" onChange={e => setDraft({ ...draft, title: e.target.value })} />
          {editing ? <>
            <Input.TextArea aria-label="编辑文稿" autoSize={{ minRows: 13, maxRows: 30 }} disabled={busy}
              className="aw-editor" value={draft.body} maxLength={100000} placeholder="输入正文，支持 Markdown…"
              onChange={e => setDraft({ ...draft, body: e.target.value, edited: true })} />
            <p className="aw-fine mt-2">请在「预览」中点「编辑此图」调整架构图，保留图中排版注释。请保留引用链接，例如 [1](#evidence-1)。</p>
          </> : hasBody ? <div className="aw-copy">{resultPreview(draft)}</div> :
            <div className="aw-blank">
              <Icon icon="solar:document-add-linear" />
              <h3>从一个研究问题开始</h3>
              <p>输入主题或选择论文，生成可编辑的大纲。之后可以逐段补充正文，插入实验表格和图注。</p>
              <div className="aw-row">
                <Button disabled={busy} onClick={() => setEditing(true)}>直接写作</Button>
                <Button disabled={busy} onClick={() => switchTo('experiment')}>打开实验可视化 ↗</Button>
              </div>
            </div>}
          {paperRefs.length > 0 && <div className="aw-refs">
            <h3>参考文献</h3>
            {paperRefs.map(p => <p key={p.key}>[{p.markers}] {p.ref} {p.incomplete &&
              <span className="rs-tag">书目信息待补全</span>}</p>)}
            <p className="aw-fine">正文编号对应原文片段。导出时仅保留正文已引用的文献，书目信息取自知识库。</p>
          </div>}
          <div className="aw-between aw-footer">
            <span>{draft.body.length.toLocaleString()} 字符 · {activeRefs.sources.length} 个原文片段</span>
            <Popconfirm title="清空当前文稿并开始新稿？" description="请先保存需要的内容，已存笔记会保留。" okText="新建" cancelText="取消"
              onConfirm={() => { setDraft(empty); setPrevious(undefined); setSuggestion(undefined); setError('');
                setOrigin(''); setEditing(false); setOriginal(empty); setMaterial(''); onTopic(''); onClosePreview(); }}>
              <button type="button" className="rs-text-button" disabled={busy}>新建文稿</button>
            </Popconfirm>
          </div>
        </>}
      </section>
    </div>}
    {active && models.visible && <ModelSettingsDialog options={models.models} onClose={() => models.setVisible(false)} onUpdated={models.refresh} />}
  </div>;
}
