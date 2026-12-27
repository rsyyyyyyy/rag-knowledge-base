import type { OnlinePaper } from '../services/api';

export type PaperAction = 'pdf' | 'abstract' | 'save';
export interface OnlinePaperAttachment {
  filename: string;
  text: string;
  basis: 'pdf' | 'abstract';
  sourceUrl: string;
}

type Client = {
  downloadOnlinePaper: (paper: OnlinePaper) => Promise<File>;
  parseFileOnly: (file: File) => Promise<{ text: string }>;
  uploadDocument: (file: File) => Promise<{ document_id: string; duplicate?: boolean }>;
};
type Result =
  | { kind: 'saved'; documentId: string; duplicate: boolean }
  | { kind: 'reading'; attachment: OnlinePaperAttachment; notice?: string };

// Never resolve a candidate a second time by title. The PDF endpoint validates
// the work ID and checks the available locations before fetching any files.
export async function prepareOnlinePaper(paper: OnlinePaper, action: PaperAction, client: Client): Promise<Result> {
  const reading = (basis: OnlinePaperAttachment['basis'], text: string, notice?: string): Result => ({
    kind: 'reading', notice, attachment: { filename: paper.title, text, basis, sourceUrl: paper.source_url },
  });
  const abstract = paper.abstract?.trim();
  if (action === 'abstract') {
    if (!abstract) throw new Error('这篇论文暂无可用摘要。');
    return reading('abstract', abstract);
  }
  if (!paper.can_download) throw new Error('这篇论文暂无可自动获取的开放 PDF。');
  if (action === 'save') {
    const { document_id, duplicate } = await client.uploadDocument(await client.downloadOnlinePaper(paper));
    return { kind: 'saved', documentId: document_id, duplicate: !!duplicate };
  }
  try {
    const file = await client.downloadOnlinePaper(paper);
    const { text } = await client.parseFileOnly(file);
    if (!text.trim()) throw new Error('PDF 未提取到可读文字。');
    return reading('pdf', text);
  } catch (error) {
    if (!abstract) throw error;
    const reason = error instanceof Error ? error.message : '无法读取开放 PDF。';
    return reading('abstract', abstract, reason + ' 本次仅提供摘要。');
  }
}
