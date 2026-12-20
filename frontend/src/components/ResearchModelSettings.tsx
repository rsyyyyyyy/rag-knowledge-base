import { AutoComplete, Button, Checkbox, Input, Modal, Select, message } from 'antd';
import { useEffect, useState } from 'react';
import { services } from './chatModels';
import { API_BASE_URL, type ModelOption } from '../services/api';
import type { useResearchModels } from './useResearchModels';

type Status = {
  official: boolean;
  model?: string;
  can_remember: boolean;
  remembered: boolean;
  configured: boolean;
  configuration_error?: string;
  direct?: boolean;
  proxy_detected?: boolean;
  last_generation?: string;
};
const path = API_BASE_URL + '/models/deepseek';
const loopback = new Set(['localhost', '127.0.0.1', '[::1]']);
const localPage = loopback.has(window.location.hostname) &&
  loopback.has(new URL(path, window.location.href).hostname);

async function settings(method: 'GET' | 'POST' | 'DELETE', body?: string, suffix: '' | '/answer' | '/probe' | `/connection?direct=${boolean}` = '') {
  if (!localPage) throw new Error('请在后端所在电脑使用 localhost 打开 NexusMind。');
  const response = await fetch(suffix === '/answer' ? API_BASE_URL + '/models/answer' : path + suffix, {
    method, body, cache: 'no-store', redirect: 'error', credentials: 'omit',
    headers: { 'Content-Type': 'application/json', 'X-NexusMind-Settings': '1' },
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error(response.status === 404 ? '请重启新版后端后再试。' :
    typeof data?.detail === 'string' ? data.detail : '无法更新模型配置。');
  if (!data || typeof data !== 'object') throw new Error('模型服务的配置响应无效，请刷新后重试。');
  return data as Status | { ok: true } | ModelOption;
}

type Props = { controller: ReturnType<typeof useResearchModels>; disabled: boolean; compact?: boolean };

export function ResearchModelSettings({ controller, disabled, compact }: Props) {
  const { current, models, select, visible, setVisible, loading, error, refresh } = controller;
  return <>
    {compact ? <Button size="small" disabled={disabled} onClick={() => setVisible(true)}>配置模型</Button> : <>
    <label htmlFor="rs-model">分析模型</label>
    <div className="flex min-w-0 flex-wrap items-center gap-2">
      <Select id="rs-model" className="w-64 max-w-full" disabled={disabled || !models.length}
        value={current?.id} onChange={select} loading={loading}
        options={models.map(m => ({ label: m.label, value: m.id }))}
        placeholder={loading ? '正在检查配置…' : error ? '无法读取模型列表' : models.length ? '请选择分析模型' : '尚未配置模型'} />
      <Button disabled={disabled} onClick={() => setVisible(true)}>配置模型</Button>
      <Button type="text" size="small" disabled={disabled} onClick={() => void refresh()}>刷新</Button>
      <span className="text-xs text-slate-500 dark:text-slate-400">
        {current ? current.local ? 'AI 使用当前本地模型' : 'AI 会将所选论文的相关片段发送给此模型'
          : '可直接使用本地中文导读'}
      </span>
    </div>
    </>}
    {visible && <ModelSettingsDialog onClose={() => setVisible(false)} onUpdated={refresh} />}
  </>;
}

type DialogProps = {
  initial?: ModelOption;
  options?: ModelOption[];
  onClose: () => void;
  onUpdated?: (preferDeepSeek: boolean) => Promise<void>;
};

export function ModelSettingsDialog({ initial, options = [], onClose, onUpdated }: DialogProps) {
  const [provider, setProvider] = useState(initial?.provider ?? 'deepseek');
  const [model, setModel] = useState(initial?.model ?? '');
  const [skipList, setSkipList] = useState(false);
  const service = services.find(item => item.value === provider)!;
  const deepseek = provider === 'deepseek';
  const custom = provider === 'custom';
  const ollama = provider === 'ollama';
  const suggestions = [...new Set([service.model, ...options.filter(m => m.provider === provider).map(m => m.model),
    ...(deepseek ? ['deepseek-v4-flash', 'deepseek-chat', 'deepseek-reasoner'] : [])])].filter(Boolean);
  const [status, setStatus] = useState<Status>();
  const [remember, setRemember] = useState(false);
  const [operation, setOperation] = useState<'probe' | 'connection' | 'POST' | 'DELETE'>();
  const pending = !!operation;
  const [failure, setFailure] = useState('');
  const [tested, setTested] = useState(false);
  useEffect(() => {
    if (!deepseek) return;
    let mounted = true;
    setFailure('');
    setStatus(undefined);
    setRemember(false);
    setTested(false);
    void settings('GET').then(info => {
      if (mounted && 'official' in info) { setStatus(info); setRemember(info.remembered); }
    }).catch(err => { if (mounted) setFailure(err instanceof Error ? err.message : '无法连接本机服务。'); });
    return () => { mounted = false; };
  }, [deepseek]);

  async function switchConnection() {
    if (pending || !status?.official || typeof status.direct !== 'boolean') return;
    const direct = !status.direct;
    setOperation('connection');
    setTested(false);
    setFailure('');
    try {
      const info = await settings('POST', undefined, `/connection?direct=${direct}`);
      if (!('official' in info) || !info.official || info.direct !== direct) {
        throw new Error('未确认连接方式变更，请重新打开配置查看。');
      }
      setStatus(info);
      message.success(info.direct ? 'DeepSeek 已切换为直连。' : 'DeepSeek 已恢复跟随系统。');
    } catch (err) {
      setFailure(err instanceof Error ? err.message : '无法更改连接方式。');
    } finally {
      setOperation(undefined);
    }
  }

  async function probe() {
    if (pending) return;
    setTested(false);
    setOperation('probe');
    setFailure('');
    setStatus(previous => previous && { ...previous, last_generation: '' });
    try {
      const result = await settings('POST', undefined, '/probe');
      if (!('ok' in result) || result.ok !== true) throw new Error('未收到有效的模型测试结果，请刷新页面后重试。');
      setTested(true);
    } catch (err) {
      setFailure(err instanceof Error ? err.message : '无法测试生成，请检查后端。');
    } finally {
      setOperation(undefined);
    }
  }

  async function change(method: 'POST' | 'DELETE', form?: HTMLFormElement) {
    if (pending) return;
    setOperation(method);
    setTested(false);
    setFailure('');
    try {
      const data = form && new FormData(form);
      const key = data?.get('apiKey') ?? '';
      const body = !data ? undefined : JSON.stringify(deepseek
        ? { key, remember, ...(initial ? {model: model.trim()} : {}) }
        : { key, provider, model: model.trim(), base_url: data.get('baseUrl'), skip_list: custom && skipList });
      const result = await settings(method, body, deepseek ? '' : '/answer');
      const id = deepseek ? 'deepseek-flash' : 'id' in result ? result.id : null;
      if (method === 'POST' && !id) throw new Error('未确认所选型号，请刷新后重试。');
      form?.reset();
      window.dispatchEvent(new CustomEvent('nexusmind-models-changed', {
        detail: {answerModelId: initial && method === 'POST' ? id : undefined},
      }));
      await onUpdated?.(method === 'POST');
      onClose();
      message.success(method === 'DELETE' ? '已停用 DeepSeek 并清除本机保存的密钥。'
        : custom && skipList ? '已启用自定义模型，尚未验证生成能力。'
        : '已验证并启用 ' + service.label + '。验证未调用模型生成。');
    } catch (err) {
      setFailure(err instanceof TypeError ? '无法连接本机服务，请检查后端。' :
        err instanceof Error ? err.message : '配置失败，请重试。');
    } finally {
      setOperation(undefined);
    }
  }

  return <Modal open title={initial ? '配置回答模型' : '配置分析模型'} footer={null}
    maskClosable={!pending} closable={!pending} keyboard={!pending} onCancel={onClose}>
    {initial ? <>
      <p className="mb-3 text-sm leading-6">选择服务商并填写对应的模型 ID。启用后，智能问答将使用所选模型处理问题、检索内容和回答。</p>
      <div className="mb-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div><label className="mb-1 block font-medium" htmlFor="chat-provider">服务商</label>
          <Select className="w-full" id="chat-provider" value={provider} disabled={pending} options={services}
            onChange={value => {
              setProvider(value);
              setModel(options.find(m => m.provider === value)?.model ?? services.find(s => s.value === value)?.model ?? '');
              setSkipList(false); setFailure(''); setStatus(undefined); setTested(false);
            }} />
        </div>
        <div><label className="mb-1 block font-medium" htmlFor="chat-model-name">模型 ID</label>
          <AutoComplete className="w-full" id="chat-model-name" value={model} disabled={pending}
            onChange={setModel} options={suggestions.map(value => ({value}))}
            placeholder="选择或输入模型 ID" allowClear />
        </div>
      </div>
      {deepseek && <p className="mb-3 text-xs leading-5 text-slate-500">DeepSeek 配置与科研工作台共用。模型 ID 可手动输入，也可保留默认值。</p>}
    </> : <p className="mb-3 text-sm leading-6">启用 DeepSeek 后，可用于全文及章节总结、图表与公式解读、论文对比、综述、创新点分析及智能问答。</p>}
    {deepseek && <>
      {!status && !failure && <p role="status">正在读取 DeepSeek 配置…</p>}
      {status?.official === false && <p>当前为自定义服务地址，请在后端配置对应密钥并刷新。</p>}
      {status?.official && typeof status.direct === 'boolean' && (
        <div className="mb-3 rounded-lg border border-slate-200 p-3 text-xs leading-5 dark:border-slate-700">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-medium">DeepSeek 连接 · {status.direct ? '直连' : '跟随系统（默认）'}</span>
            <Button size="small" htmlType="button" disabled={pending} loading={operation === 'connection'}
              onClick={() => void switchConnection()}>{status.direct ? '恢复跟随系统' : '切换为直连'}</Button>
          </div>
          <p className="mt-1 text-slate-500 dark:text-slate-400">
            {status.proxy_detected && !status.direct && '检测到系统代理。'}
            直连仅影响本项目的 DeepSeek 官方请求，不修改系统代理。切换无需重填密钥，也不会调用模型。
          </p>
        </div>
      )}
      {status?.configuration_error && !failure && <p role="alert" className="mb-3 text-sm text-red-600">{status.configuration_error}</p>}
      {status?.official && status.configured && <div className="mb-3 rounded-lg bg-slate-50 p-3 text-xs leading-5 dark:bg-slate-800">
        {status.last_generation && !failure && !tested && (
          <p className="mb-2 break-words">上次生成 · {status.last_generation}</p>
        )}
        <Button size="small" disabled={pending} loading={operation === 'probe'} onClick={() => void probe()}>测试 AI 生成</Button>
        <p className="mt-1">用已启用的密钥请求一次简短 JSON 回复，会消耗少量额度，不发送论文。</p>
        {tested && <p role="status" className="text-green-700 dark:text-green-400">已收到有效回复，结构化文本生成正常。</p>}
      </div>}
    </>}
    {(!deepseek || status?.official) && <form key={provider} autoComplete="off" onSubmit={event => {
        event.preventDefault();
        if (initial && !model.trim()) { setFailure('请填写服务商提供的模型 ID。'); return; }
        void change('POST', event.currentTarget);
      }}>
        {custom && <div className="mb-3">
          <label className="mb-1 block font-medium" htmlFor="chat-base">服务地址（Base URL）</label>
          <Input id="chat-base" name="baseUrl" required maxLength={512} disabled={pending} placeholder="https://example.com/v1" />
          <p className="mt-1 text-xs leading-5 text-slate-500">填写可信的 OpenAI 兼容地址，省略 /chat/completions。密钥和后续问答内容将发送至此地址。</p>
        </div>}
        {ollama ? <p className="mb-3 text-sm">请先启动 Ollama，输入本机已安装的模型名称。无需 API Key。</p> : <>
          <label className="mb-1 block font-medium" htmlFor="rs-key">{custom ? '自定义服务' : service.label} API Key</label>
          <Input.Password name="apiKey" id="rs-key" autoComplete="new-password" required maxLength={512}
            disabled={pending} placeholder={deepseek && status?.configured ? '输入新密钥以替换现有配置' : '粘贴该服务商提供的 API Key'} />
        </>}
        {deepseek && status ? <>
        <div className="my-3 text-sm">
          {status.can_remember && <Checkbox disabled={pending} checked={remember} onChange={e => setRemember(e.target.checked)}>
            记住密钥（当前 Windows 用户的凭据管理器）
          </Checkbox>}
          <p className="mt-2 text-xs leading-5 text-slate-500">
            {remember ? '下次启动本机后端时自动加载。' :
              status.remembered ? '验证成功后会删除已保存的密钥，新密钥仅在本次后端运行期间有效。' : '仅在本次后端运行期间有效。'}
            验证只查询 DeepSeek 官方模型列表，不上传论文或生成分析。
          </p>
        </div>
        </> : <div className="my-3 text-xs leading-5 text-slate-500">
          {custom && <Checkbox checked={skipList} disabled={pending} onChange={e => setSkipList(e.target.checked)}>
            服务不支持列出模型，跳过验证直接启用
          </Checkbox>}
          <p>{!skipList && '仅查询可用型号，不发送论文。'}配置仅在本次后端运行期间有效。开启 RAG 时需支持结构化输出。</p>
        </div>}
        <div className="flex items-center justify-end gap-2">
          {deepseek && (status?.configured || status?.remembered) && <Button htmlType="button" type="text" danger disabled={pending} loading={operation === 'DELETE'}
            onClick={() => Modal.confirm({ title: '停用并清除密钥？', content: '清除本机凭据并停用本次后端的 DeepSeek，不改变系统环境变量。',
              okText: '清除', cancelText: '取消', onOk: () => change('DELETE') })}>停用并清除</Button>}
          <Button type="primary" disabled={pending} loading={operation === 'POST'} htmlType="submit">
            {custom && skipList ? '直接启用' : '验证并启用'}
          </Button>
        </div>
      </form>}
      {failure && <p role="alert" className="mt-3 text-sm text-red-600">{failure}</p>}
    </Modal>;
}
