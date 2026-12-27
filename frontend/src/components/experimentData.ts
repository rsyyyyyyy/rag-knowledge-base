import type { ExperimentSheet } from '../services/academic';

export type Unit = 'plain' | 'percent' | 'ratio' | 'mixed';
export type Measure = {
  column: number; lower: boolean; unit: Unit;
  directionPending?: boolean; unitPending?: boolean; hasPercent?: boolean; mixedRange?: boolean;
};
export type Point = { label: string; values: (number | null)[] };
export type Kind = 'bar' | 'line' | 'radar' | 'heat';
export interface Chart {
  kind: Kind;
  title: string;
  xTitle: string;
  series: string[];
  measures: Measure[];
  points: Point[];
  demo: boolean;
  cached?: boolean;
}

export const colors = ['#355fce', '#119487', '#e09531', '#925ab7', '#cb5965', '#408ebf'];
export const kinds = { bar: '柱状图', line: '折线图', radar: '雷达图', heat: '热力图' };
export const limits = { bar: 32, line: 120, radar: 6, heat: 40 };
export const example: ExperimentSheet = {
  name: '模拟实验',
  columns: ['模型', 'Accuracy (%)', 'Macro-F1 (%)', 'Recall (%)', 'Latency (ms)'],
  rows: [
    ['Baseline', 74.2, 69.1, 71.7, 38.5],
    ['Model A', 80.6, 73.3, 79.2, 41.2],
    ['Model B', 83.9, 76.4, 81.4, 29.3],
    ['Model C', 82.3, 77.5, 78.9, 34.1],
    ['Ours', 86.7, 81.4, 83.8, 30.2],
  ],
};

// Preserve percentages in display units. Missing or non-numeric cells never become zeros.
export function numeric(cell: ExperimentSheet['rows'][number][number]) {
  if (cell === null || cell === undefined) return null;
  const s = String(cell).trim().replace(/[％%]$/, '').trim().replace(/^−/, '-');
  if (!/^[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(s)) return null;
  const n = Number(s.replace(/,/g, ''));
  return Number.isFinite(n) && Math.abs(n) < 1e100 ? n : null;
}

function direction(header: string) {
  const up = /↑|⇧|⬆|higher\s+is\s+better|越[高大多]越好/i.test(header);
  const down = /↓|⇩|⬇|lower\s+is\s+better|越[低小少]越好/i.test(header);
  if (up || down) return { lower: down && !up, directionPending: up === down };
  // Composite indicators like "error reduction" invert the usual direction.
  // When no arrow or known objective resolves the meaning, ask before ranking.
  const delta = /(?:降低|减少|提升|改善|变化|改进|节约|节省|reduc|gain|change|improv|saving|delta)/i.test(header);
  const low = /(?:\b(?:loss|error|latency|delay|time|rmse|mse|mae|params|wer|cer|perplexity|cost)s?\b|耗时|时延|延迟|错误|误差|损失|成本|耗能)/i.test(header);
  const high = /(?:\b(?:accuracy|acc|f1|recall|precision|auc|auroc|ndcg|mrr|map|bleu|iou|psnr|ssim|throughput|score)\b|准确率|精确率|召回率|覆盖率|吞吐量|得分|评分)/i.test(header);
  return { lower: low, directionPending: delta || low === high };
}

const marked = (v: unknown) => /[%％]\s*$/.test(String(v));

export function candidates(sheet: ExperimentSheet): Measure[] {
  return sheet.columns.flatMap((header, column) => {
    const cells = sheet.rows.map(row => row[column]).filter(v => numeric(v) !== null);
    if (!cells.length) return [];
    const tagged = cells.some(marked);
    const hasPercent = tagged || /[%％]/.test(header);
    const bare = cells.filter(v => !marked(v)).map(v => Math.abs(numeric(v)!));
    const small = bare.some(n => n > 0 && n <= 1);
    const mixedRange = small && bare.some(n => n > 1);
    const unitPending = (tagged && !!bare.length) || (small && (hasPercent || mixedRange &&
      /acc|precision|recall|f1|auc|正确率|准确率|精确率|召回率/i.test(header)));
    return [{ column, unit: hasPercent ? 'percent' : 'plain', hasPercent,
      unitPending, mixedRange, ...direction(header.replaceAll('_',' ')) }];
  });
}

export function getPoints(sheet: ExperimentSheet, x: number, measures: Measure[], start: number, count: number) {
  const labels = sheet.rows.slice(start, start + count).map(row => String(row[x] ?? '').trim());
  return labels.map((label, i) => ({
    label: !label ? 'Row ' + (start + i + 1)
      : labels.indexOf(label) === labels.lastIndexOf(label) ? label : label + ' (#' + (start + i + 1) + ')',
    values: measures.map(m => {
      const cell = sheet.rows[start + i][m.column];
      const n = numeric(cell);
      if (m.unitPending || n === null) return null;
      const convert = m.unit === 'ratio' || (m.unit === 'mixed' && Math.abs(n) <= 1);
      return convert && !marked(cell) ? n * 100 : n;
    }),
  }));
}

export function fmt(n: number) {
  return Math.abs(n) >= 1e6 || Math.abs(n) < .0001 && n !== 0
    ? n.toExponential(3) : String(+n.toFixed(5));
}

export function scale(points: Point[], m: Measure, j: number) {
  const values = points.map(p => p.values[j]).filter(n => n !== null);
  const low = Math.min(...values), high = Math.max(...values);
  return (value: number) => high === low ? .5 : m.lower ? (high - value) / (high - low) : (value - low) / (high - low);
}

function signed(n: number) {
  return (n > 0 ? '+' : '') + fmt(n);
}

export function compare(chart: Chart, baseline: number, target: number) {
  const { points, measures, series } = chart;
  return measures.map(({ lower, unit, directionPending }, j) => {
    const a = points[baseline]?.values[j] ?? null, b = points[target]?.values[j] ?? null;
    const absolute = a !== null && b !== null ? Number((b - a).toPrecision(12)) : null;
    const change = absolute === null || !a || a < 0 ? null : absolute * 100 / a;
    const relative = change !== null && Number.isFinite(change) ? signed(change) + '%' : '—';
    const number = (value: number | null) => value === null ? '—' : fmt(value) + (unit !== 'plain' ? '%' : '');
    const delta = absolute === null ? '—' : signed(absolute) + (unit !== 'plain' ? ' pp' : '');
    const gain = absolute === null || directionPending ? null : Math.sign(lower ? -absolute : absolute);
    const valid = points.filter(p => p.values[j] !== null);
    const optimum = (lower ? Math.min : Math.max)(...valid.map(p => p.values[j] as number));
    const best = directionPending ? [] : valid.filter(p => p.values[j] === optimum);
    return { name: series[j], from: number(a), to: number(b), delta, relative, gain, best,
      value: best.length ? number(optimum) : '—', lower };
  });
}

export function provenance(chart: Chart, english = false) {
  const source = chart.demo ? (english ? '[Simulated data] ' : '【模拟数据】')
    : (english ? '[User data, unverified] ' : '【用户数据，未核验】');
  return source + (chart.cached ? (english ? '[Excel cached values] ' : '【公式缓存】') : '');
}

export function caption(chart: Chart, baseline: number, target: number, english: boolean) {
  const { points } = chart;
  const label = provenance(chart, english);
  const head = english ? 'Comparison of ' + points.length + ' experimental conditions. '
    : '按' + chart.xTitle + '比较 ' + points.length + ' 组实验结果。';
  const details = compare(chart, baseline, target).map(r => {
    if (!r.best.length) return '';
    const best = r.best[0].label;
    const focus = points[target]?.label;
    const origin = points[baseline]?.label;
    const metric = r.name.replace(/\s*(?:[(（][%％][)）]|[%％])?\s*[↓↑]$/, '');
    const rank = r.lower ? 'lowest' : 'highest';
    const score = r.best.length > 1
      ? (english ? r.best.length + ' conditions, including ' + best + ', tied for the '
        : best + ' 等 ' + r.best.length + ' 组的 ' + metric + ' 并列')
      : (english ? best + ' recorded the ' : best + ' 的 ' + metric + ' ');
    const extrema = english
      ? score + rank + ' ' + metric + ' (' + r.value + ')'
      : score + (r.lower ? '最低' : '最高') + '（' + r.value + '）';
    if (baseline === target || r.gain === null) return extrema;
    return extrema + (english ? '. The difference in ' + metric + ' between ' + focus + ' and ' + origin + ' was ' + r.delta.replace(' pp', ' percentage points')
      : '，' + focus + ' 相较 ' + origin + ' 变化 ' + r.delta.replace(' pp', ' 个百分点'));
  }).filter(Boolean);
  const scaling = chart.kind === 'heat' || chart.kind === 'radar'
    ? (english ? ' Each metric is min–max scaled by performance. Constant scores map to 0.5.'
      : '各指标按优劣分别归一化，常数列取 0.5。') : '';
  return label + head + details.join(english ? '. ' : '；') + (english ? '.' : '。') + scaling;
}

// User labels may contain Markdown links or look like evidence markers.
function escapeCell(s: string) {
  return s.replace(/[\r\n]+/g, ' ').replace(/#evidence-/g, '＃evidence-').replace(/[\\|*_~<>\x60[\]#!]/g, c => '\\' + c);
}

export function resultText(chart: Chart, baseline: number, target: number, summary: string, source: string) {
  const rows = compare(chart, baseline, target).map(r =>
    [r.name, r.from, r.to, r.delta, r.relative]);
  const header = ['指标', chart.points[baseline].label, chart.points[target].label, '差值', '相对变化'];
  return [
    '### ' + provenance(chart) + escapeCell(chart.title), '',
    escapeCell(summary), '',
    ...[header, header.map(() => '---'), ...rows].map(cells => '| ' + cells.map(escapeCell).join(' | ') + ' |'),
    '', '来源为 ' + escapeCell(source) + '。差值为对照目标减基线，pp 表示百分点，基线非正时不计算相对变化。',
  ].join('\n');
}

// Plain data encoded as JSON inside a string literal. Never interpolate labels as Python code.
export function pythonScript(chart: Chart) {
  const data = JSON.stringify({
    kind: chart.kind, title: provenance(chart, true) + chart.title,
    x: chart.xTitle, labels: chart.points.map(p => p.label),
    values: chart.points.map(p => p.values), columns: chart.series,
    lower: chart.measures.map(m => m.lower), colors,
  });
  return `# pip install 'matplotlib>=3.6' numpy
# Data snapshots include only the displayed range. Ratio columns have been converted to percent.
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

data = json.loads(${JSON.stringify(data)})
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"],
                     "axes.unicode_minus": False, "text.parse_math": False})
y = np.array(data["values"], dtype=float)
rows, cols = y.shape
labels, columns, palette = data["labels"], data["columns"], data["colors"]
kind = data["kind"]
idx = np.arange(rows)
fig = plt.figure(figsize=(max(8, min(rows * .6, 36)), max(5, rows * .4) if kind == 'heat' else 5.5),
                 layout="constrained")
ax = fig.add_subplot(projection="polar" if kind == "radar" else None)
ax.set_title(data["title"], pad=24)
if kind in ("heat", "radar"):
    score = np.full_like(y, np.nan)
    for j in range(cols):
        valid = np.isfinite(y[:, j])
        z = y[valid, j]
        if z.size:
            scaled = (z - z.min()) / np.ptp(z) if np.ptp(z) else np.full_like(z, 0.5)
            score[valid, j] = 1 - scaled if data["lower"][j] else scaled
    if kind == "heat":
        cmap = LinearSegmentedColormap.from_list("performance", ["#ecf3fe", "#2356bd"])
        ax.imshow(score, cmap=cmap, aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(cols), columns, rotation=25, ha="right")
        ax.set_yticks(idx, labels)
        for (i, j), v in np.ndenumerate(y):
            ax.text(j, i, f"{v:.6g}" if np.isfinite(v) else "—",
                    color="white" if score[i, j] > .58 else "#192b48", ha="center", va="center")
    else:
        theta = np.linspace(0, 2 * np.pi, cols + 1)
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(theta[:-1], columns)
        ax.set_ylim(0, 1)
        for i, line in enumerate(score):
            points = np.append(line, line[0])
            ax.plot(theta, points, "o-", color=palette[i], label=labels[i])
            if np.all(np.isfinite(line)):
                ax.fill(theta, points, color=palette[i], alpha=.08)
else:
    width = .78 / cols
    for j, name in enumerate(columns):
        if kind == "bar":
            ax.bar(idx + (j - (cols - 1) / 2) * width, y[:, j], width, color=palette[j], label=name)
        else:
            ax.plot(idx, y[:, j], "o-", color=palette[j], label=name)
    step = max(1, int(np.ceil(rows / 40)))
    ax.set_xticks(idx[::step], labels[::step], rotation=25, ha="right")
    ax.set_xlabel(data["x"])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce4ef")
if kind != "heat":
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -0.2), ncol=min(3, len(labels) if kind == "radar" else cols))
fig.savefig("figure.png", dpi=300, bbox_inches="tight")
plt.show()
`;
}

export function download(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 5000);
}

export async function saveImage(el: SVGSVGElement, png: boolean) {
  const standalone = el.cloneNode(true) as SVGSVGElement;
  standalone.removeAttribute('style');
  const vector = new Blob([new XMLSerializer().serializeToString(standalone)], { type: 'image/svg+xml;charset=utf-8' });
  if (!png) return download(vector, 'figure.svg');
  const url = URL.createObjectURL(vector);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const canvas = document.createElement('canvas');
    const { width, height } = el.viewBox.baseVal;
    const scale = Math.min(4, 5600 / Math.max(width, height));
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const context = canvas.getContext('2d');
    if (!context) throw new Error('canvas unavailable');
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
    const output = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/png'));
    if (!output) throw new Error('empty png');
    download(output, 'figure.png');
  } finally { URL.revokeObjectURL(url); }
}
