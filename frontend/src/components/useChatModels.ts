import { useEffect, useRef, useState } from 'react';
import { getAvailableModels, type ModelOption } from '../services/api';
import { chatOptions, chooseChatModel } from './chatModels';

const storageKey = 'rag-answer-model';
export function useChatModels() {
  const [models, setModels] = useState(() => chatOptions([]));
  const [loading, setLoading] = useState(true);
  const [editing, edit] = useState<ModelOption>();
  const [selected, setSelected] = useState<string | null>(() => {
    try { return window.localStorage.getItem(storageKey); } catch { return null; }
  });
  const serial = useRef(0);
  const current = models.find(m => m.id === selected && m.configured);
  const open = (target?: ModelOption) => edit(target ?? current ?? models[0]);
  function select(id: string) {
    setSelected(id);
    try { window.localStorage.setItem(storageKey, id); } catch { /* session only */ }
  }
  useEffect(() => {
    let active = true;
    function refresh(event?: Event) {
      const id = ++serial.current;
      const preferred = event instanceof CustomEvent ? event.detail?.answerModelId : undefined;
      if (preferred) select(preferred);
      void getAvailableModels().then(list => {
        if (!active || id !== serial.current) return;
        const updated = chatOptions(list);
        setModels(updated);
        setSelected(prev => chooseChatModel(updated, prev));
      }).catch(() => {
        if (active && id === serial.current) { setModels(chatOptions([])); setSelected(null); }
      }).finally(() => {
        if (active && id === serial.current) setLoading(false);
      });
    }
    refresh();
    window.addEventListener('nexusmind-models-changed', refresh);
    window.addEventListener('focus', refresh);
    return () => {
      active = false;
      window.removeEventListener('nexusmind-models-changed', refresh);
      window.removeEventListener('focus', refresh);
    };
  }, []);
  return {models, loading, current, open, editing, select, close: () => edit(undefined)};
}
