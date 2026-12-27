import { useEffect, useState } from 'react';
import type { AnnotationHit, annotationHitTest } from './annotationHitTest';

type Target = AnnotationHit & { x: number };

export function AnnotationHover({ scroller, hitTest }: {
  scroller: HTMLDivElement;
  hitTest: ReturnType<typeof annotationHitTest>;
}) {
  const [target, setTarget] = useState<Target>();
  useEffect(() => {
    const hide = () => setTarget(undefined);
    function move(event: PointerEvent) {
      if (event.buttons || event.pointerType === 'touch') return hide();
      const hit = hitTest(event, true);
      if (!hit) return hide();
      setTarget(last => last?.annotation === hit.annotation && last.top === hit.top
        ? last : { ...hit, x: event.clientX });
    }
    scroller.addEventListener('pointermove', move);
    scroller.addEventListener('pointerdown', hide);
    scroller.addEventListener('pointerleave', hide);
    scroller.addEventListener('scroll', hide);
    window.addEventListener('keydown', hide);
    window.addEventListener('blur', hide);
    window.addEventListener('resize', hide);
    return () => {
      scroller.removeEventListener('pointermove', move);
      scroller.removeEventListener('pointerdown', hide);
      scroller.removeEventListener('pointerleave', hide);
      scroller.removeEventListener('scroll', hide);
      window.removeEventListener('keydown', hide);
      window.removeEventListener('blur', hide);
      window.removeEventListener('resize', hide);
    };
  }, [scroller, hitTest]);

  if (!target) return null;
  const width = Math.min(310, window.innerWidth - 24);
  const above = target.top > window.innerHeight / 2;
  return <div role="tooltip" className="pointer-events-none fixed z-[990] overflow-hidden whitespace-pre-wrap rounded-lg border border-l-[3px] border-slate-200 bg-white px-3 py-2 text-[13px] leading-relaxed text-slate-800 shadow-lg [overflow-wrap:anywhere] dark:border-slate-600 dark:bg-slate-800 dark:text-slate-100"
    style={{ maxWidth: width, maxHeight: '40vh', borderLeftColor: target.annotation.color,
      left: Math.min(Math.max(12, target.x - 24), window.innerWidth - width - 12),
      top: above ? target.top - 8 : target.bottom + 8, transform: above ? 'translateY(-100%)' : undefined }}>
    {target.annotation.note}
  </div>;
}
