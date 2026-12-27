import type { AnnotationDraft, PdfAnnotation } from '../services/api';

type Row = { saved?: PdfAnnotation; current?: PdfAnnotation; writing?: boolean };
type Storage = {
  create: (doc: string, version: string, draft: AnnotationDraft) => Promise<PdfAnnotation>;
  update: (doc: string, id: string, patch: Partial<AnnotationDraft>) => Promise<PdfAnnotation>;
  remove: (doc: string, id: string) => Promise<void>;
};

// Stable local keys survive a server-assigned ID and a delete followed by undo.
export function annotationSession(doc: string, version: string, storage: Storage,
  render: (items: PdfAnnotation[], undo: boolean) => void, fail: (message: string) => void) {
  const rows = new Map<string, Row>();
  const history: { id: string; before?: PdfAnnotation }[] = [];
  const pending = new Set<Promise<void>>();
  let counter = 0;
  function refresh() {
    render(Array.from(rows.values()).flatMap(row => row.current ? [row.current] : []), history.length > 0);
  }
  // One writer per mark. Further edits (including undo) change the desired state immediately.
  async function flush(row: Row, id: string) {
    row.writing = true;
    try {
      while (true) {
        const { saved, current } = row;
        if (!current) {
          if (!saved) break;
          await storage.remove(doc, saved.id);
          row.saved = undefined;
        } else {
          const { note, kind, color, page_index, rects, quote } = current;
          if (!saved) {
            row.saved = await storage.create(doc, version, { note, kind, color, page_index, rects, quote });
          } else {
            const patch: Partial<AnnotationDraft> = {};
            if (saved.note !== note) patch.note = note;
            if (saved.color !== color) patch.color = color;
            if (saved.kind !== kind) patch.kind = kind;
            if (!Object.keys(patch).length) break;
            row.saved = await storage.update(doc, saved.id, patch);
          }
        }
      }
    } catch {
      const lost = row.current;
      row.current = row.saved && { ...row.saved, id };
      for (let i = history.length - 1; i >= 0; --i) {
        if (history[i].id === id) history.splice(i, 1);
      }
      refresh();
      if (lost || row.saved) fail('标注保存失败，已恢复到上次保存的状态。');
    } finally {
      row.writing = false;
    }
  }
  function change(id: string, current?: PdfAnnotation, undo = false) {
    const row = rows.get(id)!;
    if (!undo) {
      history.push({ id, before: row.current });
      if (history.length > 50) history.shift();
    }
    row.current = current;
    refresh();
    if (!row.writing) {
      const task = flush(row, id);
      pending.add(task);
      void task.finally(() => pending.delete(task));
    }
  }
  return {
    pending, key: JSON.stringify([doc, version]),
    load(items: PdfAnnotation[]) {
      const known = new Set(Array.from(rows.values(), r => r.saved?.id));
      for (const item of items) {
        if (!known.has(item.id)) rows.set(item.id, { saved: item, current: item });
      }
      refresh();
    },
    create(draft: AnnotationDraft) {
      const id = 'draft-' + ++counter;
      const now = new Date().toISOString();
      rows.set(id, {});
      change(id, { ...draft, id, version_id: version, document_id: doc, created_at: now, updated_at: now });
    },
    update(id: string, draft: Partial<Pick<AnnotationDraft, 'note' | 'color' | 'kind'>>) {
      const current = rows.get(id)?.current;
      if (current) change(id, { ...current, ...draft });
    },
    remove(id: string) {
      if (rows.get(id)?.current) change(id);
    },
    undo() {
      const last = history.pop();
      if (last) change(last.id, last.before, true);
    },
  };
}
