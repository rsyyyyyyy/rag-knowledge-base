import { useDeferredValue, useMemo, useState } from 'react';
import { Button, Checkbox, Input, Select } from 'antd';
import type { ExperimentSheet } from '../services/academic';
import { kinds } from './experimentData';
import { chartDefaults, formats, isSimulation, parseTable, rankingSample, type TableFormat } from './parseTable';

export type PasteSource = { text: string; format: TableFormat; hasHeader?: boolean; simulated?: boolean };
type Props = {
  initial?: PasteSource;
  onCancel: () => void;
  onApply: (sheet: ExperimentSheet, source: PasteSource) => void;
};

type Preview = (ReturnType<typeof parseTable> & { plan: ReturnType<typeof chartDefaults>; error?: never })
  | { error: string; sheet?: never; format?: never; plan?: never };

function preview({ text, format, hasHeader, simulated }: PasteSource): Preview {
  if (!text.trim()) return { error: '' };
  try {
    const parsed = parseTable(text, format, hasHeader ?? 'auto');
    parsed.sheet.simulated = simulated || isSimulation(parsed.sheet);
    return { ...parsed, plan: chartDefaults(parsed.sheet) };
  } catch (e) {
    return { error: e instanceof Error ? e.message : '无法读取表格，请检查格式。' };
  }
}

export default function ExperimentPaste({ initial, onCancel, onApply }: Props) {
  const [source, setSource] = useState<PasteSource>(initial ?? { text: '', format: 'auto' });
  const current = useDeferredValue(source);
  const { sheet, format, plan, error } = useMemo(() => preview(current), [current]);
  const pending = source !== current;
  return <section className="exp-paste" aria-label="粘贴表格">
    <div className="exp-paste-grid">
      <div>
        <div className="exp-tools">
          <label htmlFor="exp-paste-input">表格内容</label>
          <div className="exp-buttons">
            <button className="rs-text-button" type="button"
              onClick={() => setSource({ text: rankingSample, format: 'auto', simulated: true })}>填入测试数据</button>
            <button className="rs-text-button" type="button" disabled={!source.text}
              onClick={() => setSource({ text: '', format: 'auto' })}>清空</button>
          </div>
        </div>
        <Input.TextArea id="exp-paste-input" autoFocus rows={8} wrap="off" spellCheck={false}
          value={source.text} onChange={e => setSource({ ...source, text: e.target.value })}
          aria-invalid={!!error} placeholder={'从 Excel 或 WPS 复制包含表头的区域，按 Ctrl + V 粘贴。\n也可输入 CSV 或 Markdown 表格，例如：\n\n模型,得分 (%),误差\n方案 A,82.6,0.25\n方案 B,87.3,0.18'} />
        <Checkbox checked={source.hasHeader ?? sheet?.has_header ?? true}
          onChange={e => setSource({ ...source, hasHeader: e.target.checked })}>首行为表头</Checkbox>
        <small>请核对自动识别结果。取消勾选即可保留第一行。空值可填 NA，公式请先转成计算结果。</small>
        {(source.simulated || sheet?.simulated) && <small>模拟数据，编辑后仍标为模拟。请点击“清空”再粘贴自己的数据。</small>}
      </div>
      <div>
        <div className="exp-tools">
          <span>数据预览{sheet && ' · ' + sheet.rows.length + ' 行 × ' + sheet.columns.length + ' 列'}</span>
          <Select size="small" aria-label="表格分隔格式" value={source.format}
            options={Object.entries(formats).map(([value, label]) => ({ value, label }))}
            onChange={format => setSource({ ...source, format })} />
        </div>
        {error ? <p role="alert" className="rs-warning">{error}</p> : sheet && plan ? <>
          <div className="rs-table">
            <table style={{ minWidth: sheet.columns.length * 122 }}>
              <thead><tr>{sheet.columns.map((name, i) => <th key={i} scope="col">{name}</th>)}</tr></thead>
              <tbody>{sheet.rows.slice(0, 5).map((row, i) => <tr key={i}>
                {row.map((v,j) => <td key={j}>{v ?? '—'}</td>)}
              </tr>)}</tbody>
            </table>
          </div>
          <small>{formats[format]}{sheet.rows.length > 5 && ' · 仅预览前 5 行'} · 分类列为「{sheet.columns[plan.x] ?? '数据行号'}」</small>
        </> : <div className="exp-placeholder">粘贴后将在这里预览前 5 行，自动识别分类列与数值指标。</div>}
      </div>
    </div>
    <div className="exp-tools exp-paste-foot">
      <span role="status">{pending ? '正在解析…' : plan
        ? '推荐' + kinds[plan.kind] + ' · ' + (plan.total > 6 ? '先绘制前 6 项指标' : plan.total + ' 项指标') + '，生成后可调整'
        : '仅在浏览器中处理，确认前保留当前图表。'}</span>
      <div className="exp-buttons">
        <Button onClick={onCancel}>取消</Button>
        <Button type="primary" disabled={!sheet || pending}
          onClick={() => sheet && !pending && onApply(sheet, { ...source, simulated: sheet.simulated })}>生成图表</Button>
      </div>
    </div>
  </section>;
}
