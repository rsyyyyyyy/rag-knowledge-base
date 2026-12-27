import { forwardRef } from 'react';
import { colors, fmt, provenance, scale, type Chart } from './experimentData';

const ink = '#142b4e';
const muted = '#52637b';
const grid = '#dee6f0';
function short(s: string, length: number) {
  return s.length <= length ? s : s.slice(0, length - 1) + '…';
}

function Cartesian({ chart, width }: { chart: Chart; width: number }) {
  const { points, series, kind } = chart;
  const data = points.flatMap(p => p.values.filter(n => n !== null));
  const top = 16, bottom = 253, left = 91, right = width - 21;
  const min = Math.min(...data), max = Math.max(...data);
  const pad = (max - min || Math.abs(min) || 1) / 10;
  const low = kind === 'line' ? min - pad : Math.min(0, min - (min < 0 ? pad : 0));
  const high = kind === 'line' ? max + pad : Math.max(0, max + (max > 0 ? pad : 0)) || (low < 0 ? 0 : 1);
  const interval = (high - low) / 5 || 1;
  const base = Math.pow(10, Math.floor(Math.log10(interval))) || 1;
  const tick = ([1, 2, 2.5, 5, 10].find(n => n * base >= interval) || 10) * base;
  const lo = Math.floor(low / tick) * tick;
  const hi = Math.ceil(high / tick) * tick;
  const ticks = Math.round((hi - lo) / tick);
  const gap = (right - left) / points.length;
  const center = (i: number) => left + (i + .5) * gap;
  const y = (n: number) => bottom - (n - lo) / (hi - lo) * (bottom - top);
  const barWidth = Math.min(65, gap * .72 / series.length);
  const dense = gap < 94;
  const step = Math.ceil(48 / gap);
  const showLabels = points.length * series.length <= 16 && barWidth > 33;
  return <>
    {Array.from({ length: ticks + 1 }, (_, i) => {
      const n = (Math.round(lo / tick) + i) * tick;
      return <g key={i}>
        <line x1={left} x2={right} y1={y(n)} y2={y(n)} stroke={grid} strokeDasharray="4 4" />
        <text x={left - 12} y={y(n) + 4} fill={muted} textAnchor="end">{fmt(n)}</text>
      </g>;
    })}
    {lo <= 0 && hi >= 0 && <line x1={left} x2={right} y1={y(0)} y2={y(0)} stroke="#aebcd0" />}
    {points.map((p, i) => i % step === 0 &&
      <text key={i} transform={'translate(' + center(i) + ',277)' + (dense ? ' rotate(-32)' : '')}
        textAnchor={dense ? 'end' : 'middle'} fontSize={12} fill={muted}>
        {short(p.label, dense ? 7 : Math.floor(gap / 12))}<title>{p.label}</title>
      </text>)}
    <text x={(left + right) / 2} y={dense ? 344 : 312} fill={ink} textAnchor="middle">{short(chart.xTitle, 54)}</text>
    {series.map((title, j) => <g key={j} fill={colors[j]}>
      {points.map((p, i) => {
        const v = p.values[j], prev = points[i - 1]?.values[j];
        if (v === null) return null;
        const tooltip = p.label + ' · ' + title + ' = ' + fmt(v);
        const x = center(i) + (j - (series.length - 1) / 2) * barWidth;
        return kind === 'bar'
          ? <g key={i}>
            <rect x={x - barWidth * .45} width={barWidth * .9} y={Math.min(y(0), y(v))}
              height={Math.abs(y(v) - y(0))} rx={2}><title>{tooltip}</title></rect>
            {showLabels && fmt(v).length * 7 < barWidth && <text x={x} y={y(v) + (v < 0 ? 14 : -6)}
              textAnchor="middle" fontSize="11">{fmt(v)}</text>}
          </g>
          : <g key={i}>
            {prev != null && <line x1={center(i - 1)} y1={y(prev)} x2={center(i)} y2={y(v)}
              stroke={colors[j]} strokeWidth="2.5" />}
            <circle cx={center(i)} cy={y(v)} r="4.25" stroke="#fff" strokeWidth="1.4"><title>{tooltip}</title></circle>
          </g>;
      })}
    </g>)}
  </>;
}

function Heat({ chart, width }: { chart: Chart; width: number }) {
  const { measures, points, series } = chart;
  const cw = (width - 166) / measures.length;
  return <>
    {points.map((p, i) => <text x="139" y={56 + i * 32} textAnchor="end" key={i}>
      {short(p.label, 12)}<title>{p.label}</title></text>)}
    {measures.map((m, j) => {
      const score = scale(points, m, j);
      return <g key={j} transform={'translate(' + (146 + cw * j) + ',0)'}>
        <text x={cw / 2} y="23" textAnchor="middle" fill={muted}>
          {short(series[j], Math.floor(cw / 11))}<title>{series[j]}</title>
        </text>
        {points.map((p, i) => {
          const v = p.values[j], n = v === null ? 0 : score(v);
          const color = [236 - 201 * n, 243 - 157 * n, 254 - 65 * n].map(Math.round);
          return <g key={i} transform={'translate(0,' + (35 + 32 * i) + ')'}>
            <title>{p.label + ' · ' + series[j] + ' = ' + (v === null ? '—' : fmt(v))}</title>
            <rect x="2" y="1" width={cw - 4} height="30" rx="3" fill={v === null ? '#f1f1f1' : 'rgb(' + color.join(',') + ')'} />
            <text x={cw / 2} y="21" textAnchor="middle" fill={n > .6 ? '#fff' : ink}>{v === null ? '—' : fmt(v)}</text>
          </g>;
        })}
      </g>;
    })}
  </>;
}

function Radar({ chart, width }: { chart: Chart; width: number }) {
  const { points, measures, series } = chart;
  const coord = (j: number, r: number) => {
    const angle = j / series.length * 2 * Math.PI;
    return { x: width / 2 + r * Math.sin(angle), y: 175 - r * Math.cos(angle) };
  };
  const axes = measures.map((m, j) => scale(points, m, j));
  const polygon = (r: number) => series.map((_, j) => {
    const p = coord(j, r);
    return p.x + ',' + p.y;
  }).join(' ');
  return <>
    {[1, .75, .5, .25].map(n => <polygon key={n} points={polygon(n * 135)} fill="none" stroke={grid} />)}
    {series.map((s, j) => {
      const p = coord(j, 135);
      const { x, y } = coord(j, 158);
      return <g key={j}>
        <line x1={width / 2} y1="175" x2={p.x} y2={p.y} stroke={grid} />
        <text x={x} y={y + 4} textAnchor={Math.abs(x - width / 2) < 10 ? 'middle' : x > width / 2 ? 'start' : 'end'}
          fill={muted}>{short(s, 17)}<title>{s}</title></text>
      </g>;
    })}
    {points.map((p, i) => {
      const coords = p.values.map((v, j) => v === null ? null : coord(j, axes[j](v) * 135));
      return <g key={i} fill={colors[i]} stroke={colors[i]} strokeWidth="2">
        {coords.every(c => c !== null) && <polygon points={coords.map(c => [c.x, c.y].join(',')).join(' ')} fillOpacity=".08" />}
        {coords.map((c, j) => {
          const next = coords[(j + 1) % coords.length];
          return c && <g key={j}>
            {next && coords.includes(null) && <line x1={c.x} y1={c.y} x2={next.x} y2={next.y} />}
            <circle cx={c.x} cy={c.y} r="4" stroke="#fff" strokeWidth="1">
              <title>{p.label + ' · ' + series[j] + ' = ' + fmt(p.values[j]!)}</title>
            </circle>
          </g>;
        })}
      </g>;
    })}
  </>;
}

export default forwardRef<SVGSVGElement, { chart: Chart }>(function ExperimentFigure({ chart }, ref) {
  const { kind, points, series } = chart;
  const keys = kind === 'radar' ? points.map(p => p.label) : kind === 'heat' ? [] : series;
  const width = Math.max(816, kind === 'bar' ? 116 + points.length * (22 + series.length * 9)
    : kind === 'line' ? 116 + points.length * 10 : kind === 'heat' ? 166 + series.length * 150 : 816);
  const across = Math.min(keys.length, Math.floor(width / 213));
  const rows = keys.length ? Math.ceil(keys.length / across) : 0;
  const offset = 54 + rows * 24;
  const normalized = kind === 'heat' || kind === 'radar';
  const height = offset + (kind === 'heat' ? 86 + points.length * 32 : kind === 'radar' ? 390 :
    (width - 112) / points.length < 94 ? 366 : 334);
  return <svg ref={ref} width={width} height={height} viewBox={'0 0 ' + width + ' ' + height}
    aria-label={chart.title} role="img" fontFamily="Arial, Microsoft YaHei, sans-serif" fontSize="13" fill={ink}
    style={{ width: '100%', minWidth: width * .77, maxWidth: width * 1.22, margin: '0 auto', height: 'auto' }}>
    <title>{provenance(chart) + chart.title}</title>
    <rect width={width} height={height} fill="#fff" />
    <text x={width / 2} y="31" textAnchor="middle" fontSize="18" fontWeight="600">
      {provenance(chart) + short(chart.title, 42 - provenance(chart).length)}
    </text>
    {keys.map((k, i) => {
      const row = Math.floor(i / across);
      const count = Math.min(across, keys.length - row * across);
      return <g key={i} transform={'translate(' + ((width - count * 213) / 2 + 25 + (i % across) * 213) + ',' + (53 + row * 24) + ')'}>
        <rect width="12" height="12" fill={colors[i]} rx="3" />
        <text x="19" y="11" fontSize="12">{short(k, 16)}<title>{k}</title></text>
      </g>;
    })}
    <g transform={'translate(0,' + offset + ')'}>
      {kind === 'radar' ? <Radar chart={chart} width={width} /> : kind === 'heat' ? <Heat chart={chart} width={width} />
        : <Cartesian chart={chart} width={width} />}
    </g>
    {normalized && <text x={width / 2} y={height - 16} fill={muted} fontSize="12" textAnchor="middle">
      {kind === 'heat' ? '数值为原值，颜色越深表现越优' : '越靠外表现越优'} · 各指标独立归一化至 [0, 1]，常数列取 0.5</text>}
  </svg>;
});
