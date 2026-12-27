import { API_BASE_URL, type Source } from './api';
import { provenance, type Provenance } from './provenance';

export type AnalysisMode = 'compare' | 'review' | 'gaps';
export type AnalysisMethod = 'model' | 'compatible' | 'local';
export type NoteKind = AnalysisMode | 'answer' | 'annotation' | 'manual' | 'visual' | 'writing';
export const kindNames: Record<NoteKind, string> = {
  compare: '论文对比', review: '文献综述', gaps: '创新点分析',
  answer: '问答', annotation: '原文标注', manual: '随笔', visual: '图表解读', writing: '学术写作',
};

export interface Draft extends Provenance {
  verification?: 'review_required' | 'source_linked_review_required';
  title: string;
  kind: NoteKind;
  body: string;
  sources: Source[];
  tags?: string[];
}
export interface Note extends Draft {
  id: string;
  tags: string[];
  revision: number;
  updated_at: string;
}
export interface NoteSummary extends Omit<Note, 'body' | 'sources'> { preview: string }
export interface Analysis {
  mode: AnalysisMode;
  generation?: 'local' | 'hybrid' | 'model';
  model_label?: string;
  compatible_retry?: boolean;
  rows: { dimension: string; cells: { document_id: string; text: string; citations: number[] }[] }[];
  markdown: string;
  sources: Source[];
  warnings: string[];
}

export function researchError(status: number, detail: unknown) {
  if (status === 404 && (!detail || detail === 'Not Found')) {
    return new Error('当前后端缺少该接口。请重启本项目的后端，并确认网页连接到了正确的端口。');
  }
  const info = Array.isArray(detail) ? detail.map(item => item?.msg).filter(Boolean).join('，') : detail;
  return new Error(typeof info === 'string' && info ? info : '请求失败，请检查后端服务。');
}

async function researchRequest(path: string, options?: RequestInit) {
  const response = await fetch(API_BASE_URL + '/research' + path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw researchError(response.status, body?.detail);
  }
  return response;
}

function payload(data: unknown, method = 'POST') {
  return { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) };
}

export async function runAnalysis(data: {
  mode: AnalysisMode; document_ids: string[]; dimensions: string[]; topic: string; model_id?: string;
}, signal: AbortSignal, method: AnalysisMethod = 'model'): Promise<Analysis> {
  // Explicit local requests must never redirect or fall back to the model endpoint.
  const local = method === 'local';
  const response = await researchRequest(local ? '/local-synthesis' : '/synthesize', {
    ...payload({ ...data, compatible: method === 'compatible' }), signal,
    redirect: local ? 'error' : 'follow',
  });
  return response.json();
}

export async function listNotes(query: string, kind: string, offset: number, signal: AbortSignal):
Promise<{ total: number; notes: NoteSummary[] }> {
  const params = new URLSearchParams({ q: query, kind, offset: String(offset), limit: '12' });
  return (await researchRequest('/notes?' + params, { signal })).json();
}

export async function readNote(id: string, signal?: AbortSignal): Promise<Note> {
  return (await researchRequest('/notes/' + encodeURIComponent(id), { signal })).json();
}

export async function saveNote(draft: Draft, existing?: Note): Promise<Note> {
  if (!existing) return (await researchRequest('/notes', payload(draft))).json();
  return (await researchRequest('/notes/' + encodeURIComponent(existing.id),
    payload({ ...draft, revision: existing.revision }, 'PUT'))).json();
}

export async function removeNote(note: NoteSummary) {
  await researchRequest('/notes/' + encodeURIComponent(note.id) + '?revision=' + note.revision, { method: 'DELETE' });
}

export async function exportResearch(title: string, markdown: string, sources: Source[], format: 'docx' | 'md', status: Provenance = {}) {
  const prepared = format === 'docx' && /mermaid|latex|tikz/.test(markdown)
    ? (await import('../components/manuscriptFigures')).prepareWordFigures(markdown, title)
    : { markdown, images: [] };
  const res = await researchRequest('/export', payload({ title, markdown: prepared.markdown, sources, format, ...provenance(status) }));
  let file = await res.blob();
  if (prepared.images.length) {
    file = await (await import('./figurePng')).addWordImages(file, prepared.images);
  }
  const url = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = url;
  link.download = title.replace(/[\\/:*?"<>|]/g, '_').slice(0, 100) + '.' + format;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 30000);
}
