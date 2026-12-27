import type { DiagramSpec } from '../components/paperDiagram';
import { API_BASE_URL, type Source } from './api';
import { researchError } from './research';

export type WritingMode = 'outline' | 'abstract' | 'introduction' | 'related' | 'methods' | 'experiment'
  | 'results' | 'conclusion' | 'translate' | 'polish' | 'diagram';
export type WritingRequest = {
  mode: WritingMode;
  topic: string;
  text: string;
  document_ids: string[];
  model_id?: string;
  language: 'zh' | 'en';
  local: boolean;
  diagram_format: 'mermaid' | 'tikz';
};
export type WritingResult = {
  architecture?: DiagramSpec;
  body: string;
  sources: Source[];
  warnings: string[];
  generation: 'model' | 'local';
};
export type ExperimentSheet = {
  name: string;
  columns: string[];
  rows: (string | number | null)[][];
  has_header?: boolean;
  header_inferred?: boolean;
  formula_count?: number;
  missing_cache?: number;
  simulated?: boolean;
};

async function post<T>(path: string, body: BodyInit, signal?: AbortSignal): Promise<T> {
  const response = await fetch(API_BASE_URL + '/research/' + path, {
    method: 'POST', body, redirect: 'error', signal,
    headers: typeof body === 'string' ? { 'Content-Type': 'application/json' } : undefined,
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) throw researchError(response.status, data?.detail);
  if (!data) throw new Error('未收到有效数据，请确认后端已启动。');
  return data;
}

export function writeSection(data: WritingRequest, signal: AbortSignal) {
  return post<WritingResult>('writing', JSON.stringify(data), signal);
}

export async function importExperiments(file: File, signal?: AbortSignal, hasHeader?: boolean): Promise<ExperimentSheet[]> {
  const form = new FormData();
  form.append('file', file);
  const query = hasHeader === undefined ? '' : '?has_header=' + hasHeader;
  const { sheets } = await post<{ sheets: ExperimentSheet[] }>('experiments/import' + query, form, signal);
  if (!sheets?.length) throw new Error('文件中没有可用的数据表。');
  return sheets;
}
