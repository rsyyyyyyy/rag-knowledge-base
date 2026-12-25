import type { ExperimentSheet } from '../services/academic';
import { candidates, example, numeric, type Kind } from './experimentData.ts';

export const rankingSample = `训练轮次,MRR@10 (%),nDCG@10 (%),MAP@10 (%)
1,42.0,51.0,35.0
2,46.8,54.9,38.1
3,50.2,58.7,41.6
4,52.9,61.5,43.8
5,54.1,62.6,45.2
6,53.7,62.2,44.9
7,56.5,65.4,47.3
8,56.0,65.0,47.0`;

export const formats = {
  auto: '自动识别', tsv: '制表符（Excel / WPS）', csv: '逗号（CSV）', markdown: 'Markdown 表格',
  semicolon: '分号', chinese: '中文逗号', space: '空格',
} as const;
export type TableFormat = keyof typeof formats;
type Format = Exclude<TableFormat, 'auto'>;

const separators = { tsv: '\t', csv: ',', semicolon: ';', chinese: '，' };

function detect(header: string): Format {
  // Quoted column names may themselves contain a delimiter.
  const plain = header.replace(/"[^"]*"/g, '');
  if (plain.includes('\t')) return 'tsv';
  if (plain.includes('|')) return 'markdown';
  if (plain.includes(';')) return 'semicolon';
  if (plain.includes(',')) return 'csv';
  if (plain.includes('，')) return 'chinese';
  return /\s/.test(plain.trim()) ? 'space' : 'tsv';
}

// Read quoted spreadsheet cells without treating tabs, commas or line breaks
// inside a quoted field as column or record boundaries.
function* delimited(text: string, sep: string) {
  let row: string[] = [], field = '';
  let quoted = false, closed = false, line = 1, physical = 1;
  for (let i = 0; i <= text.length; i++) {
    const c = text[i] ?? '\n';
    if (quoted) {
      if (c !== '"') field += c;
      else if (text[i + 1] === '"') { field += '"'; i++; }
      else { quoted = false; closed = true; }
    } else if (c === sep || c === '\n') {
      row.push(field.trim());
      if (row.length > 100) throw new Error('最多支持 100 列。');
      field = '';
      closed = false;
      if (c === '\n') {
        yield { row, line };
        row = [];
        line = physical + 1;
      }
    } else if (!field && !closed && c === '"') quoted = true;
    else if (closed && !/\s/.test(c)) throw new Error('引号后出现额外内容，请检查分隔符或双引号。');
    else field += c;
    if (c === '\n') physical++;
    if (field.length > 4096) throw new Error('单个单元格最多 4096 个字符。');
  }
  if (quoted) throw new Error('有未闭合的双引号，请检查粘贴的表格。');
}

function* plainRows(text: string, format: 'space' | 'markdown') {
  const lines = text.split('\n');
  const wide = / {2,}/.test(lines.find(s => s.trim())?.trim() ?? '');
  for (let i = 0; i < lines.length; i++) {
    const value = lines[i].trim();
    if (!value) continue;
    if (format === 'space') {
      yield { line: i + 1, row: value.split(wide ? /\s{2,}/ : /\s+/, 101) };
    } else {
      const cells = value.replace(/^\||(?<!\\)\|$/g, '').split(/(?<!\\)\|/, 101);
      const row = cells.map(s => s.trim().replace(/\\\|/g, '|').replace(/^\*\*(.+)\*\*$/, '$1'));
      if (row.every(s => /^:?-+:?$/.test(s))) continue;
      yield { line: i + 1, row };
    }
  }
}

function columnNames(row: string[]) {
  const used = new Set<string>();
  return row.map((label, i) => {
    const base = label || '列 ' + (i + 1);
    let name = base, n = 1;
    while (used.has(name)) name = base + ' (' + ++n + ')';
    used.add(name);
    return name;
  });
}

export function parseTable(input: string, selected: TableFormat = 'auto', hasHeader: boolean | 'auto' = true) {
  if (input.length > 4_000_000) throw new Error('表格超过 400 万字符，请分批粘贴。');
  const text = input.replace(/^\uFEFF/, '').replace(/\r\n?/g, '\n');
  const header = text.match(/^.*\S.*$/m)?.[0];
  if (!header) throw new Error('请粘贴含列名的表格。');
  const format = selected === 'auto' ? detect(header) : selected;
  const records = format === 'space' || format === 'markdown'
    ? plainRows(text, format) : delimited(text, separators[format]);
  const sheet: ExperimentSheet = { name: '粘贴表格', columns: [], rows: [] };
  for (const { row, line } of records) {
    if (row.length > 100) throw new Error('最多支持 100 列。');
    if (row.some(s => s.length > 4096)) throw new Error('单个单元格最多 4096 个字符。');
    if (!row.some(Boolean)) continue;
    if (!sheet.columns.length) {
      sheet.has_header = hasHeader === 'auto' ? !row.some(s => numeric(s) !== null) : hasHeader;
      if (sheet.has_header && row.filter(Boolean).every(s => numeric(s) !== null)) {
        throw new Error('首行全是数值，请补上列名或取消勾选“首行为表头”。');
      }
      sheet.columns = columnNames(sheet.has_header ? row : row.map(() => ''));
      if (sheet.has_header) continue;
    }
    if (row.length !== sheet.columns.length) {
      throw new Error('第 ' + line + ' 行有 ' + row.length + ' 列，表头有 ' + sheet.columns.length +
        ' 列。请检查分隔符，缺失值可填 NA。');
    }
    if (sheet.rows.length >= 5000 || (sheet.rows.length + 1) * row.length > 100_000) {
      throw new Error('最多支持 5000 行数据、10 万个数据单元格，请分批粘贴。');
    }
    sheet.rows.push(row.map(s => s || null));
  }
  if (!sheet.rows.length) throw new Error('首行填写列名，下方至少需要一行实验数据。');
  if (!candidates(sheet).length) throw new Error('未识别到数值列，请检查分隔符，并将单位写在列名中。');
  return { sheet, format };
}

// Defaults are suggestions only. The chart controls remain editable after import.
export function chartDefaults(sheet: ExperimentSheet, available = candidates(sheet)) {
  const x = available.length && available.every(m => m.column === 0) ? (sheet.columns.length > 1 ? 1 : -1) : 0;
  const metrics = available.filter(m => m.column !== x);
  const measures = metrics.slice(0, 6);
  const timeAxis = x >= 0 && /轮次|轮数|步数|日期|年份|月份|时间点|\b(epoch|step|iteration|year|date)s?\b/i.test(sheet.columns[x]);
  const mixed = new Set(measures.map(m => m.unit)).size > 1;
  const kind: Kind = mixed ? 'heat' : timeAxis && sheet.rows.length > 1 ? 'line' : 'bar';
  return { x, measures, kind, total: metrics.length };
}

// Match cell contents even if a copied example has renamed headers. Edits to
// in-app samples also carry explicit provenance independently of this check.
const sample = parseTable(rankingSample).sheet;
function sameData(sheet: ExperimentSheet, template: ExperimentSheet) {
  return sheet.columns.length === template.columns.length && sheet.rows.length === template.rows.length &&
    sheet.rows.every((row, i) => row.every((v, j) =>
      (numeric(v) ?? v) === (numeric(template.rows[i][j]) ?? template.rows[i][j])));
}
export function isRankingSample(sheet: ExperimentSheet) {
  return sameData(sheet, sample);
}
export function isSimulation(sheet: ExperimentSheet) {
  return !!sheet.simulated || isRankingSample(sheet) || sameData(sheet, example);
}
