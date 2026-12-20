import { Button, Select } from 'antd';
import { ModelSettingsDialog } from './ResearchModelSettings';
import type { useChatModels } from './useChatModels';

export function ChatModelPicker({ control, disabled }: {control: ReturnType<typeof useChatModels>; disabled: boolean}) {
  const { models, current, loading, editing, open, close, select } = control;
  return <>
    <Select aria-label="回答模型" size="small" variant="borderless" value={current?.id ?? null}
      onSelect={value => {
        const target = models.find(m => m.id === value);
        if (target?.configured) select(value);
        else open(target);
      }}
      options={models.map(m => ({value: m.id, label: m.label + (m.configured ? '' : ' · 去配置')}))}
      placeholder={loading ? '加载模型…' : '选择模型'} disabled={disabled}
      loading={loading} popupMatchSelectWidth={false}
      style={{minWidth: 94, maxWidth: 190, flexShrink: 1}}
      title={current?.label ?? '选择模型或点击配置模型输入密钥'} />
    <Button type={current ? 'text' : 'primary'} size="small" disabled={disabled}
      className="shrink-0" onClick={() => open()}>配置模型</Button>
    {editing && <ModelSettingsDialog initial={editing} options={models} onClose={close} />}
  </>;
}
