import { useEffect, useRef, useState } from 'react';

const preference = 'nexusmind.sidebar.expanded';
const desktop = '(min-width: 64rem)';

export function useSidebar() {
  const [wide, setWide] = useState(() => window.matchMedia(desktop).matches);
  const [expanded, setExpanded] = useState(() => {
    try { return localStorage.getItem(preference) !== 'false'; } catch { return true; }
  });
  const [overlay, setOverlay] = useState(false);
  const toggleRef = useRef<HTMLButtonElement>(null);
  const mainRef = useRef<HTMLElement>(null);

  useEffect(() => {
    const media = window.matchMedia(desktop);
    const resize = () => {
      setWide(media.matches);
      setOverlay(false);
    };
    media.addEventListener('change', resize);
    return () => media.removeEventListener('change', resize);
  }, []);

  useEffect(() => {
    const main = mainRef.current;
    if (!overlay || !main) return;
    main.inert = true;
    const dismiss = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented || event.isComposing) return;
      if ((event.target as Element).closest?.('[role="dialog"]')) return;
      setOverlay(false);
      toggleRef.current?.focus();
    };
    window.addEventListener('keydown', dismiss);
    return () => {
      main.inert = false;
      window.removeEventListener('keydown', dismiss);
    };
  }, [overlay]);

  function toggle() {
    if (!wide) {
      setOverlay(open => !open);
      return;
    }
    setExpanded(!expanded);
    try { localStorage.setItem(preference, String(!expanded)); } catch { /* Session only. */ }
  }

  return { open: wide ? expanded : overlay, overlay, toggle, toggleRef, mainRef, closeOverlay: () => setOverlay(false) };
}
