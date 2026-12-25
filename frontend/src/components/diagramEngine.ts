import ELK from 'elkjs/lib/elk-api.js';
import workerUrl from 'elkjs/lib/elk-worker.min.js?url';
import { arrange, type DiagramSpec, type Direction, type Paper } from './paperDiagram';

export async function arrangeDiagram(spec: DiagramSpec, direction: Direction | 'auto', paper: Paper) {
  const worker = new Worker(workerUrl);
  const engine = new ELK({ workerFactory: () => worker });
  let timer: number | undefined;
  try {
    return await Promise.race([arrange(spec, direction, paper, engine), new Promise<never>((_, reject) => {
      worker.addEventListener('error', () => reject(new Error('布局引擎未加载，请刷新页面后重试。')));
      timer = window.setTimeout(() => reject(new Error('布局超时，请精简模块后重试。')), 20000);
    })]);
  } finally {
    window.clearTimeout(timer);
    worker.terminate();
  }
}
