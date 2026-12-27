import { useEffect, useRef, useState } from 'react';
import type { ComponentPropsWithoutRef, ReactNode, Ref } from 'react';
import { message } from 'antd';

type Props = Omit<ComponentPropsWithoutRef<'button'>, 'onClick' | 'onSave'> & {
  name: string;
  label: '文件名' | '文献名' | '文件夹名';
  onActivate?: () => void;
  onSave: (value: string) => Promise<void>;
  buttonRef?: Ref<HTMLButtonElement>;
  trailing?: ReactNode;
};

export function EditableName({ name, label, onActivate, onSave, buttonRef, children, trailing, className, style, ...props }: Props) {
  const [draft, setDraft] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const pending = useRef<number | undefined>(undefined);
  const finished = useRef(false);
  const suffix = label === '文件名' && name.lastIndexOf('.') > 0 ? name.slice(name.lastIndexOf('.')) : '';
  const stem = name.slice(0, name.length - suffix.length);
  useEffect(() => () => window.clearTimeout(pending.current), []);

  const edit = () => {
    window.clearTimeout(pending.current);
    finished.current = false;
    setDraft(stem);
  };

  async function finish(cancel = false) {
    if (finished.current || draft === null) return;
    finished.current = true;
    let value = draft.trim();
    if (suffix && value.toLowerCase().endsWith(suffix.toLowerCase()) && value !== stem) {
      value = value.slice(0, -suffix.length).trim();
    }
    if (cancel || !value || value === stem) {
      if (!cancel && !value) message.warning(label + '不能为空');
      setDraft(null);
      return;
    }
    setSaving(true);
    try {
      await onSave(value + suffix);
    } catch (error) {
      message.error(error instanceof Error ? error.message : '重命名失败，请重试');
    } finally {
      setSaving(false);
      setDraft(null);
    }
  }

  if (draft !== null) {
    return <div className={`flex min-w-0 items-center ${className ?? ''}`} style={style}
      onClick={event => event.stopPropagation()} onDoubleClick={event => event.stopPropagation()}>
      {children}
      <div className="flex min-w-0 flex-1 items-center rounded bg-white px-1.5 text-slate-800 ring-1 ring-brand-500 dark:bg-slate-900 dark:text-slate-100">
        <input autoFocus value={draft} readOnly={saving} aria-label={'编辑' + label}
          maxLength={label === '文献名' ? 512 : 255 - suffix.length}
          className="min-w-0 flex-1 bg-transparent py-0.5 text-inherit outline-none"
          onFocus={event => event.currentTarget.select()}
          onChange={event => setDraft(event.target.value)} onBlur={() => void finish()}
          onKeyDown={event => {
            event.stopPropagation();
            if (event.nativeEvent.isComposing || (event.key !== 'Enter' && event.key !== 'Escape')) return;
            event.preventDefault();
            void finish(event.key === 'Escape');
          }} />
        {suffix && <span className="shrink-0 text-slate-400">{suffix}</span>}
      </div>
    </div>;
  }

  return <button {...props} type="button" ref={buttonRef} className={className} style={style}
    title={name}
    onClick={event => {
      event.stopPropagation();
      window.clearTimeout(pending.current);
      if (!onActivate || event.detail > 1) return;
      // Wait only for clicks on the name. Icons and keyboard activation stay immediate.
      if (event.detail === 0 || !!(event.target as Element).closest('svg')) onActivate();
      else pending.current = window.setTimeout(onActivate, 300);
    }}
    onDoubleClick={event => { event.stopPropagation(); edit(); }}
    onKeyDown={event => {
      if (event.key === 'F2') { event.preventDefault(); edit(); }
    }}>
    {children}<span className="block min-w-0 truncate">{name}</span>{trailing}
  </button>;
}
