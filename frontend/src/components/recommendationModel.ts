import type { Document, Source } from '../services/api';
import type { Paper } from './graphModel';

export const relationLabels = {
  interest: '兴趣相关', foundation: '参考文献', followup: '后续引用', dataset: '共用数据集',
  method: '共用方法', topic: '相同方向', similar: '主题词相近', term: '共同提及',
} as const;
export type Relation = keyof typeof relationLabels;
export type Reason = {kind:Relation; label:string; origin:string|null; proofs: Source[]; count:number};
export type Recommendation = {id:string; question?:string; question_origin?:string; question_proof?:Source; signals?:Reason[]; reasons:string[]};
export interface Suggestions {
  recommendations: Recommendation[];
  papers:Paper[]; available:number;
  favorites:number; recent:number; profile:string[]; seed_id?:string|null;
}
export const tabs = {
  focus:'优先阅读', foundation:'追溯参考', followup:'后续引用', dataset:'共用数据集',
  method:'共用方法', all:'全部关联', saved:'稍后读', hidden:'已隐藏',
} as const;
export type Tab = keyof typeof tabs;
export type Feedback = { saved: string[]; hidden: string[] };
export type Row = { paper: Paper; item?:Recommendation };

export function restoreFeedback(text: string | null): Feedback {
  try {
    const data = JSON.parse(text || '{}');
    const ids = (v:unknown) => Array.isArray(v) ? [...new Set(v.filter((s):s is string=>
      typeof s==='string' && s.length>0 && s.length<=160))].slice(0,1000) : [];
    const hidden = ids(data.hidden);
    return { hidden, saved:ids(data.saved).filter(id=>!hidden.includes(id)) };
  } catch { return {saved:[],hidden:[]}; }
}

export function mark(feedback: Feedback, key:keyof Feedback, id:string):Feedback {
  const next={saved:feedback.saved.filter(k=>k!==id),hidden:feedback.hidden.filter(k=>k!==id)};
  if (!feedback[key].includes(id)) next[key]=[id,...next[key]].slice(0,1000);
  return next;
}

export function buildLists(result: Suggestions, feedback: Feedback, interests:string, seedId?:string, library?:Document[]) {
  const papers = new Map(result.papers.map(p=>[p.id,p]));
  const byId = new Map(result.recommendations.map(r=>[r.id,r]));
  // A queued paper stays accessible when the backend is working on another 100-paper subset.
  for(const {id,metadata:m} of library || []) {
    if (papers.has(id) || (!feedback.saved.includes(id) && !feedback.hidden.includes(id))) continue;
    papers.set(id,{id,filename:m.filename,title:String(m.title || m.filename),year:Number(m.year)||null,
      authors:[],topics:[],doi:'',tags:[],favorite:!!m.is_favorite,
      read:!!m.last_accessed_at && String(m.last_accessed_at)>m.uploaded_at});
  }
  const rows = (ids:string[]):Row[] => ids.flatMap(id=>{
    const paper=papers.get(id);
    return paper ? [{paper,item:byId.get(id)}] : [];
  });
  const all = rows(result.recommendations.map(i=>i.id).filter(id=>!feedback.hidden.includes(id) && id!==seedId));
  const matching = (list:Row[],kind:Relation) => list.filter(r=>r.item?.signals?.some(s=>s.kind===kind));
  const hasInterest = !!interests && result.recommendations.some(r => r.signals);
  const focus=hasInterest ? matching(all,'interest') : all;
  const lists:Record<Tab,Row[]> = {
    focus, foundation:matching(focus,'foundation'), followup:matching(focus,'followup'), dataset:matching(focus,'dataset'),
    method:matching(focus,'method'), all, saved:rows(feedback.saved), hidden:rows(feedback.hidden),
  };
  return {papers,lists};
}

export function primaryReason(item:Recommendation|undefined, tab:Tab) {
  const signals=item?.signals || [];
  return signals.find(s=>s.kind===tab) ?? signals[0];
}

export function why(reason:Reason, origin:string) {
  const {label}=reason;
  switch (reason.kind) {
    case 'interest': return '兴趣匹配 · '+label;
    case 'foundation': return origin+' 的参考文献列出了本篇（按'+label+'匹配）';
    case 'followup': return '本篇引用了 '+origin+'（按'+label+'匹配）';
    case 'dataset': return '与 '+origin+' 都使用了 '+label+'，可对照数据划分与评价指标';
    case 'method': return '与 '+origin+' 都使用了 '+label+'，可对照模块设计与消融实验';
    case 'topic': return '与 '+origin+' 同属「'+label+'」方向';
    case 'similar': return '与 '+origin+' 有相近的主题词「'+label+'」，相关性待核对';
    case 'term': return '与 '+origin+' 都提到 '+label+'，尚未确认用途相同';
  }
}
