import type { ModelOption } from '../services/api';

export const services = [
  { value: 'deepseek', label: 'DeepSeek', model: 'deepseek-flash' },
  { value: 'qwen', label: '通义千问', model: 'qwen-plus' },
  { value: 'moonshot', label: 'Kimi（Moonshot）', model: 'moonshot-v1-8k' },
  { value: 'openai', label: 'OpenAI', model: 'gpt-4o-mini' },
  { value: 'ollama', label: '本地 Ollama', model: 'qwen2.5:7b' },
  { value: 'custom', label: '自定义（OpenAI 兼容）', model: '' },
];

export function chatOptions(list: ModelOption[]) {
  return services.flatMap(service => {
    const options = list.filter(item => item.provider === service.value);
    if (options.length) return options;
    return [{ id: 'setup:' + service.value, provider: service.value, label: service.label,
      model: service.model, configured: false, local: service.value === 'ollama' }];
  }).concat(list.filter(item => !services.some(service => service.value === item.provider)));
}

export function chooseChatModel(options: ModelOption[], previous: string | null) {
  const saved = options.find(m => m.configured && m.id === previous);
  // An expired selection must not redirect a pending question to a different provider.
  if (previous && !saved) return null;
  return saved?.id ?? options.find(m => m.configured && m.provider === 'deepseek')?.id ??
    options.find(m => m.configured)?.id ?? null;
}
