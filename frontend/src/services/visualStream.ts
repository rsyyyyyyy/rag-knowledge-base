import type { Source } from './api';

type Update = { type: 'status'; message: string } | { type: 'delta'; text: string } | { type: 'evidence'; sources: Source[] };
type Terminal<T> = { type: 'done'; result: T } | { type: 'error'; message: string; partial?: T };

/** A UTF-8 character or a JSON line may be split across any number of network chunks. */
export async function readVisualStream<T>(response: Response, update: (event: Update) => void): Promise<Terminal<T>> {
  if (!response.body) throw new Error('未收到解读数据，请检查后端。');
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  const invalid = () => new Error('解读响应格式异常，请刷新页面或使用兼容模式。');
  try {
    for (;;) {
      const { value, done } = await reader.read();
      const lines = (buffer + (value ?? '')).split('\n');
      buffer = done ? '' : lines.pop() ?? '';
      for (const line of lines) {
        if (!line.trim()) continue;
        let event: Update | Terminal<T>;
        try {
          event = JSON.parse(line);
        } catch {
          throw invalid();
        }
        if (event?.type === 'done' && event.result) return event;
        if (event?.type === 'error' && typeof event.message === 'string') return event;
        if (event?.type === 'delta' && typeof event.text === 'string') update(event);
        else if (event?.type === 'status' && typeof event.message === 'string') update(event);
        else if (event?.type === 'evidence' && Array.isArray(event.sources)) update(event);
        else throw invalid();
      }
      if (done) throw new Error('解读连接提前中断，未收到完整回答。');
    }
  } finally {
    // A terminal event is sufficient. No need to wait for the server to close its connection.
    void reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
