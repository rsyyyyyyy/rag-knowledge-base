import { useCallback, useEffect, useRef, useState } from 'react';
import { getAvailableModels, type ModelOption } from '../services/api';

export function useResearchModels(active: boolean) {
  const [models, setModels] = useState<ModelOption[]>([]);
  const [selection, select] = useState<string>();
  const [visible, setVisible] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);
  const serial = useRef({ value: 0 });
  const refresh = useCallback(async (preferDeepSeek = false) => {
    const id = ++serial.current.value;
    try {
      const available = (await getAvailableModels()).filter(item => item.configured);
      if (id !== serial.current.value) return;
      setModels(available);
      // Only the pre-existing default is auto-selected. Other providers require an explicit choice.
      select(previous => {
        const deepseek = available.find(m => m.provider === 'deepseek')?.id;
        if (preferDeepSeek) return deepseek;
        if (previous) return available.some(item => item.id === previous) ? previous : undefined;
        return deepseek;
      });
      setError(false);
    } catch {
      if (id === serial.current.value) { setError(true); setModels([]); }
    } finally {
      if (id === serial.current.value) setLoading(false);
    }
  }, []);
  useEffect(() => {
    if (!active) return;
    const tracker = serial.current;
    const onFocus = () => { void refresh(); };
    onFocus();
    window.addEventListener('focus', onFocus);
    return () => { tracker.value++; window.removeEventListener('focus', onFocus); };
  }, [active, refresh]);
  const current = models.find(m => m.id === selection);
  return { models, current, select, loading, error, visible, setVisible, refresh };
}
