import type { Source } from './api';

export interface ChatProgress {
  type: 'progress';
  stage: 'retrieval' | 'assessment' | 'read_visual' | 'read_candidates' | 'search_evidence' | 'read_parent' | 'answer';
  message: string;
  round: number;
}

/** Progress is transient. Never append it to the answer or replay it after the first token. */
export async function readChatStream(
  response: Response,
  onChunk: (chunk: string) => void,
  onComplete: (sources: Source[], tokenUsage: number, finalAnswer?: string, route?: string) => void,
  onVerifyingCitations?: () => void,
  onProgress?: (progress: ChatProgress) => void,
) {
  if (!response.body) throw new Error('未收到问答数据，请重试。');
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  let sources: Source[] = [];
  let finalAnswer: string | undefined;
  let answering = false;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      const lines = (buffer + (value ?? '')).split('\n');
      buffer = done ? '' : lines.pop() ?? '';
      for (const line of lines) {
        if (!line.trim()) continue;
        const data = JSON.parse(line);
        if (data.type === 'progress') {
          if (!answering && typeof data.message === 'string' && data.message.trim()
            && Number.isSafeInteger(data.round) && data.round >= 0) {
            onProgress?.(data);
          }
        } else if (data.type === 'text' && data.content) {
          answering = true;
          onChunk(data.content);
        } else if (data.type === 'answer') {
          answering = true;
          finalAnswer = data.content;
        } else if (data.type === 'verifying_citations') {
          answering = true;
          onVerifyingCitations?.();
        } else if (data.type === 'sources') {
          sources = data.sources;
        } else if (data.type === 'error') {
          throw new Error(data.message);
        } else if (data.type === 'end') {
          onComplete(sources, data.token_usage ?? 0, finalAnswer, data.route);
          return;
        }
      }
      if (done) throw new Error('问答响应意外中断，请重试');
    }
  } finally {
    void reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
