const origins = {
  unknown: '来源待确认', manual: '用户提供', local: '本地模板或导读', model: 'AI 生成',
  hybrid: '混合来源', extract: '原文摘录', diagram: '按描述生成的示意图', experiment: '用户导入或示例数据',
};

export type Provenance = {
  generation?: keyof typeof origins;
  warnings?: string[];
  edited?: boolean;
};

export function statusLabel({ generation, edited }: Provenance, cited: boolean) {
  return [origins[generation || 'unknown'], edited && '已编辑',
    cited ? '引用可定位，生成结论待核实' : '内容待核实'].filter(Boolean).join(' · ');
}

export function provenance({ generation, warnings, edited }: Provenance): Provenance {
  return { generation, warnings, edited };
}

export function combineOrigins(previous: Provenance, next: Provenance): Provenance {
  return {
    generation: previous.generation === next.generation ? previous.generation : 'hybrid',
    warnings: [...new Set([...(previous.warnings || []), ...(next.warnings || [])])],
    edited: !!(previous.edited || next.edited),
  };
}
