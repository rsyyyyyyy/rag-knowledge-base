import { useEffect, useMemo, useRef, useState } from 'react';
import { Button, Checkbox, Input, Pagination, Select, message } from 'antd';
import { Icon } from '@iconify/react';
import { importExperiments, type ExperimentSheet } from '../services/academic';
import ExperimentFigure from './ExperimentFigure';
import ExperimentPaste, { type PasteSource } from './ExperimentPaste';
import { chartDefaults, isSimulation } from './parseTable';
import {
  candidates, caption, compare, download, example, getPoints, kinds, limits, pythonScript, resultText, saveImage,
  type Chart, type Kind, type Measure, type Unit,
} from './experimentData';
import './experiment-lab.css';

type Props = { onInsert: (markdown: string) => void };
const icons = { bar: 'chart-square', line: 'graph-up', radar: 'radar-2', heat: 'widget-4' };

function RawData({ sheet }: { sheet: ExperimentSheet }) {
  const [page, setPage] = useState(1);
  const start = (page - 1) * 10;
  return <details className="exp-raw">
    <summary>查看原始数据 · {sheet.rows.length} 行 × {sheet.columns.length} 列</summary>
    <div className="rs-table">
      <table style={{ minWidth: sheet.columns.length * 145 }}>
        <thead><tr>{sheet.columns.map((label, j) => <th key={j} scope="col">{label}</th>)}</tr></thead>
        <tbody>{sheet.rows.slice(start, start + 10).map((r, i) => <tr key={i}>
          {r.map((cell, j) => <td key={j}>{cell ?? '—'}</td>)}
        </tr>)}</tbody>
      </table>
    </div>
    {sheet.rows.length > 10 && <Pagination current={page} size="small" onChange={setPage} total={sheet.rows.length}
      pageSize={10} showSizeChanger={false} />}
  </details>;
}

function Workspace({ sheet, name, onInsert }: Props & { sheet: ExperimentSheet; name: string }) {
  const demo = isSimulation(sheet);
  const [cacheReviewed, setCacheReviewed] = useState(false);
  const cached = !!sheet.formula_count;
  const available = useMemo(() => candidates(sheet), [sheet]);
  const [initial] = useState(() => chartDefaults(sheet, available));
  const [x, setX] = useState(initial.x);
  const [kind, setKind] = useState<Kind>(sheet === example ? 'bar' : initial.kind);
  const [page, setPage] = useState(1);
  const [measures, setMeasures] = useState(() => sheet === example ? initial.measures.slice(0, 3) : initial.measures);
  const [baseline, setBaseline] = useState(0);
  const [target, setTarget] = useState(Math.min(sheet.rows.length, limits[kind]) - 1);
  const [english, setEnglish] = useState(false);
  const [title, setTitle] = useState('');
  const svg = useRef<SVGSVGElement>(null);
  const columns = sheet.columns.map((label, value) => ({ label, value }));
  const limit = limits[kind];
  const start = (page - 1) * limit;
  const points = getPoints(sheet, x, measures, start, limit);
  const series = measures.map(m => {
    const label = sheet.columns[m.column].replace(/[↑↓⇧⇩⬆⬇]/g, '').trim();
    return label + (m.unit !== 'plain' && !/[%％]/.test(label) ? ' (%)' : '') + (m.lower ? ' ↓' : ' ↑');
  });
  const pointOptions = points.map((p, value) => ({ label: p.label, value }));
  const defaultTitle = sheet === example ? '模型性能对比' : sheet.name + ' · 实验结果';
  const chart: Chart = { demo, cached, kind, title: title.trim() || defaultTitle,
    xTitle: x < 0 ? '数据行号' : sheet.columns[x], series, measures, points };
  const missing = points.reduce((sum, p) => sum + p.values.filter(v => v === null).length, 0);
  const problem = cached && !cacheReviewed ? '请先检查原始数据并确认公式已在 Excel 中重算。'
    : measures.some(m => m.unitPending || m.directionPending) ? '请在“指标方向与单位”中确认标为待选的项目，再生成图表和排名。'
    : !available.length ? '未找到数值列，请检查文件格式。'
    : !measures.length ? '请至少选择一个数值指标，分类列不能同时用作指标。'
      : kind === 'radar' && measures.length < 3 ? '雷达图需要至少 3 个数值指标。'
        : missing === measures.length * points.length ? '当前区间没有有效数值，请调整区间或指标。' : '';
  const mixedScales = (kind === 'bar' || kind === 'line') && measures.some(m => m.unit === 'plain')
    && measures.some(m => m.unit !== 'plain');
  const rows = !problem ? compare(chart, baseline, target) : [];
  const summary = !problem ? caption(chart, baseline, target, english) : '';
  const source = (demo ? '模拟数据' : name + ' / ' + sheet.name) + ' · 第 ' + (start + 1) + '–' + (start + points.length) + ' 条';
  function choosePage(n: number, type = kind) {
    setKind(type);
    setPage(n);
    setBaseline(0);
    setTarget(Math.min(limits[type], sheet.rows.length - (n - 1) * limits[type]) - 1);
  }
  function setSetting(column: number, patch: Partial<Measure>) {
    setMeasures(prev => prev.map(m => m.column === column ? { ...m, ...patch } : m));
  }
  function image(png: boolean) {
    if (svg.current) void saveImage(svg.current, png).catch(() => message.error('图片导出失败，请尝试使用 SVG。'));
  }
  return <>
    {sheet.has_header !== undefined && <small>{sheet.header_inferred && '自动识别 · '}
      {sheet.has_header ? '首行用作表头' : '首行已保留为数据'} · {sheet.rows.length} 条记录
      {sheet.header_inferred && '。请检查行数和列名。如有误，在“导入文件”旁指定首行用途后重新导入。'}</small>}
    {cached && <div className="rs-warning">
      <p>此表有 {sheet.formula_count} 个公式，{sheet.missing_cache ?? 0} 个没有可用缓存，按缺失处理。只读取上次保存的缓存值，不执行公式。缓存可能过期，请在 Excel 重算并保存后导入。</p>
      <Checkbox checked={cacheReviewed} onChange={e => setCacheReviewed(e.target.checked)}>已检查重算结果，同意使用该表缓存值</Checkbox>
    </div>}
    <RawData sheet={sheet} />
    <div className="exp-layout">
      <section className="exp-settings" aria-label="实验图表设置">
        <h3>图表设置</h3>
        <label htmlFor="exp-title">图标题</label>
        <Input id="exp-title" value={title} onChange={e => setTitle(e.target.value)} placeholder={chart.title} maxLength={35} />
        <label htmlFor="exp-x">分类列</label>
        <Select id="exp-x" value={x} options={[{ value: -1, label: '数据行号' }, ...columns]} showSearch optionFilterProp="label" onChange={i => {
          setX(i);
          const keep = measures.filter(m => m.column !== i);
          setMeasures(keep.length ? keep : available.filter(m => m.column !== i).slice(0, 3));
        }} />
        <label htmlFor="exp-y">数值指标 · 最多 6 项</label>
        <Select id="exp-y" mode="multiple" allowClear maxCount={6} optionFilterProp="label"
          placeholder="选择数值列" value={measures.map(m => m.column)}
          options={available.filter(m => m.column !== x).map(m => columns[m.column])}
          onChange={ids => setMeasures(ids.map((id: number) =>
            [...measures, ...available].find(m => m.column === id)!))} />
        {!!measures.length && <>
          <h4>指标方向与单位</h4>
          {measures.map(({ column, lower, unit, unitPending, directionPending, hasPercent, mixedRange }) => {
            const label = sheet.columns[column];
            return <div className="exp-metric" key={column}>
              <div>{label}</div>
              <Select size="small" aria-label={label + ' 优劣方向'} value={directionPending ? undefined : lower ? 1 : 0}
                placeholder="待选方向" status={directionPending ? 'warning' : undefined}
                options={[{ value: 0, label: '↑ 高优' }, { value: 1, label: '↓ 低优' }]}
                onChange={v => setSetting(column, { lower: !!v, directionPending: false })} />
              <Select size="small" aria-label={label + ' 单位'} value={unitPending ? undefined : unit}
                placeholder="待选单位" status={unitPending ? 'warning' : undefined}
                options={[{ value: 'plain', label: '原值', disabled: hasPercent }, { value: 'percent', label: '百分数 %' },
                  { value: 'ratio', label: '比例 ×100%' },
                  ...(mixedRange ? [{ value: 'mixed', label: '仅 |值|≤1 转换' }] : [])]}
                onChange={(v: Unit) => setSetting(column, { unit: v, unitPending: false })} />
              {(unitPending || unit === 'mixed') && <small style={{gridColumn:'1 / -1'}}>
                {mixedRange ? '若 80 和 0.9 分别代表 80% 和 90%，请选择“仅 |值|≤1 转换”。此选项将 1 转为 100%，不适用于 1 代表 1% 的列。'
                  : '单位可能混用。0.9 是 0.9% 请选择“百分数”，表示 90% 请选择“比例”。'}
              </small>}
            </div>;
          })}
          <small>列名的 ↑ ↓ 优先。百分数保留原值，比例仅将未带 % 的数字乘以 100，百分比之差用百分点表示。</small>
        </>}
      </section>
      <section className="exp-plot" aria-label="实验可视化">
        <div className="exp-tools">
          <div className="exp-kinds" role="group" aria-label="图表类型">
            {(Object.keys(kinds) as Kind[]).map(k =>
              <button type="button" key={k} aria-pressed={k === kind} onClick={() => choosePage(1, k)}>
                <Icon icon={'solar:' + icons[k] + '-linear'} />{kinds[k]}
              </button>)}
          </div>
          <div className="exp-buttons">
            <Button size="small" disabled={!!problem} onClick={() => image(true)}>高清 PNG</Button>
            <Button size="small" disabled={!!problem} onClick={() => image(false)}>SVG</Button>
            <Button size="small" disabled={!!problem} onClick={() =>
              download(new Blob([pythonScript(chart)], { type: 'text/plain;charset=utf-8' }), 'plot.py')}>Python 代码</Button>
          </div>
        </div>
        {sheet.rows.length > limit && <div className="exp-tools exp-range">
          <span>仅分析并导出第 {start + 1}–{start + points.length} 条，共 {sheet.rows.length} 条</span>
          <Pagination size="small" current={page} total={sheet.rows.length} pageSize={limit} showSizeChanger={false}
            onChange={n => choosePage(n)} simple />
        </div>}
        {problem ? <div className="rs-empty">{problem}</div> : <>
          {mixedScales && <p className="rs-warning">当前共用纵轴，同时包含原值和百分数。跨单位比较建议改用热力图。</p>}
          {missing > 0 && <p role="status" className="rs-warning">{missing} 个单元格为空或非数值，已从计算中排除。图中保留空缺。</p>}
          <div className="exp-canvas" tabIndex={0}><ExperimentFigure ref={svg} chart={chart} /></div>
          <div className="exp-tools exp-comparison">
            <h3>对比分析</h3>
            <div className="exp-buttons">
              <label htmlFor="exp-base">基线</label>
              <Select id="exp-base" size="small" value={baseline} onChange={setBaseline} options={pointOptions} />
              <label htmlFor="exp-target">目标</label>
              <Select id="exp-target" size="small" value={target} onChange={setTarget} options={pointOptions} />
            </div>
          </div>
          <div className="rs-table">
            <table style={{ minWidth: 640 }}>
              <thead><tr>{['指标', '基线', '目标', '差值', '相对变化', '表现'].map(s => <th key={s} scope="col">{s}</th>)}</tr></thead>
              <tbody>{rows.map((row, j) => <tr key={j}>
                <td>{row.name}</td><td>{row.from}</td><td>{row.to}</td><td>{row.delta}</td>
                <td>{row.relative}</td><td className={row.gain === 1 ? 'exp-gain' : row.gain === -1 ? 'exp-loss' : ''}>
                  {row.gain === null ? '缺少数据' : row.gain === 0 ? '持平' : row.gain > 0 ? '提升' : '下降'}</td>
              </tr>)}</tbody>
            </table>
          </div>
          <small>差值为目标减基线。pp 表示百分点，基线小于或等于 0 时不计算相对变化。仅描述数值差异，不代表统计显著性。</small>
          <div className="exp-caption">
            <div className="exp-tools">
              <h3>图注 <small>根据当前数据生成</small></h3>
              <div className="exp-buttons">
                <button className="rs-text-button" type="button" onClick={() => setEnglish(!english)}>
                  {english ? '中文图注' : '英文图注'}
                </button>
                <Button size="small" onClick={async () => {
                  try { await navigator.clipboard.writeText(summary); message.success('已复制图注'); }
                  catch { message.warning('无法访问剪贴板，请手动复制。'); }
                }}>复制</Button>
                <Button size="small" type="primary" onClick={() => onInsert(resultText(chart, baseline, target, summary, source))}>
                  插入图注与对比表
                </Button>
              </div>
            </div>
            <p>{summary}</p>
          </div>
        </>}
      </section>
    </div>
  </>;
}

export default function ExperimentLab({ onInsert }: Props) {
  const [sheets, setSheets] = useState<ExperimentSheet[]>([example]);
  const [name, setName] = useState('模拟数据');
  const [index, setIndex] = useState(0);
  const [revision, setRevision] = useState(0);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [header, setHeader] = useState<'auto'|'header'|'data'>('auto');
  const [pasted, setPasted] = useState<PasteSource>();
  const [editing, setEditing] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const request = useRef<AbortController | null>(null);
  useEffect(() => () => request.current?.abort(), []);
  function load(newSheets: ExperimentSheet[], filename: string, source?: PasteSource) {
    setPasted(source);
    setEditing(false);
    setSheets(newSheets);
    setName(filename);
    setRevision(r => r + 1);
    setIndex(0);
    setError('');
  }
  async function upload(file: File) {
    if (file.size > 5242880) return setError('文件超过 5 MB，请精简后再导入。');
    const controller = new AbortController();
    request.current = controller;
    setLoading(true);
    setError('');
    try {
      const data = (await importExperiments(file, controller.signal, header === 'auto' ? undefined : header === 'header'))
        .filter(s => s.rows.length && s.columns.length);
      if (!data.length) throw new Error('未找到有数据的工作表。');
      if (data.some(s => s.has_header === undefined)) throw new Error('当前后端不支持首行和公式检查，请更新后端后再导入。');
      if (!controller.signal.aborted) load(data, file.name);
    } catch (e) {
      if (!controller.signal.aborted) setError(e instanceof Error ? e.message : '导入失败，请检查文件。');
    } finally {
      if (!controller.signal.aborted) setLoading(false);
      request.current = null;
    }
  }
  return <div className="exp-lab rs-surface">
    <div className="exp-tools">
      <div className="exp-buttons">
        <h3>{name}</h3>
        <span className="rs-tag">{isSimulation(sheets[index]) ? '模拟数据 · 仅供演示' : '用户数据 · 未核验'}</span>
        {sheets.length > 1 && <Select aria-label="工作表" value={index} style={{ width: 190 }}
          options={sheets.map((s, i) => ({ value: i, label: s.name }))} onChange={setIndex} />}
      </div>
      <div className="exp-buttons">
        <input ref={input} hidden aria-label="选择实验数据" type="file" accept=".csv,.tsv,.xlsx"
          onChange={e => { const file = e.target.files?.[0]; e.target.value = ''; if (file) void upload(file); }} />
        <Button disabled={loading || editing} onClick={() => load([example], '模拟数据')}>载入示例</Button>
        <Select aria-label="导入文件首行用途" value={header} disabled={loading || editing} onChange={setHeader}
          options={[{value:'auto',label:'自动识别首行'},{value:'header',label:'首行为表头'},{value:'data',label:'首行为数据'}]} />
        <Button disabled={editing} loading={loading} icon={<Icon icon="solar:upload-linear" />}
          onClick={() => input.current?.click()}>导入文件</Button>
        <Button type="primary" disabled={loading || editing} aria-expanded={editing}
          icon={<Icon icon="solar:clipboard-text-linear" />}
          onClick={() => { setEditing(true); setError(''); }}>
          {pasted ? '编辑粘贴表格' : '粘贴表格'}
        </Button>
      </div>
    </div>
    <small>可直接粘贴 Excel、WPS、CSV 或 Markdown 表格，也可导入 CSV、TSV 和 .xlsx 文件（最大 5 MB）。无需调用 AI。</small>
    {editing && <ExperimentPaste initial={pasted} onCancel={() => setEditing(false)}
      onApply={(sheet, source) => load([sheet], '剪贴板', source)} />}
    {error && <p role="alert" className="rs-warning">{error} 仍显示上次成功载入的数据。</p>}
    <Workspace key={revision + '-' + index} name={name} sheet={sheets[index]} onInsert={onInsert} />
  </div>;
}
