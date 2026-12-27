import type { ReactNode } from 'react';
import { underlineColors } from './underlineColors';

export function UnderlinePicker({ children, color, onPick, below = false }: {
  children: ReactNode;
  color: string;
  onPick: (color: string) => void;
  below?: boolean;
}) {
  return <div className="group/underline relative">
    {children}
    <div className={`invisible absolute left-1/2 z-20 -translate-x-1/2 group-hover/underline:visible group-focus-within/underline:visible ${below ? 'top-full pt-2' : 'bottom-full pb-2'}`}>
      <div role="group" aria-label="下划线颜色"
        className="flex items-center gap-0.5 rounded-xl border border-slate-200 bg-white p-1 shadow-lg dark:border-slate-600 dark:bg-slate-900">
        {underlineColors.map(([name, value]) => (
          <button key={value} type="button" aria-label={name + '下划线'} aria-pressed={value === color}
            onMouseDown={event => event.preventDefault()} onClick={() => onPick(value)}
            className="grid size-7 place-items-center rounded-lg hover:bg-slate-100 dark:hover:bg-slate-700">
            <span className="grid size-4 place-items-center rounded-full text-white" style={{ backgroundColor: value }}>
              {value === color && <svg aria-hidden="true" viewBox="0 0 12 12" width="12" height="12">
                <path d="M2.5 6 5 8.5l4.5-5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
              </svg>}
            </span>
          </button>
        ))}
      </div>
    </div>
  </div>;
}
