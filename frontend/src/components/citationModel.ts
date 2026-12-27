import type { Document, OnlinePaper, Source } from '../services/api';
import type { Paper } from './graphModel';
import type { Suggestions } from './recommendationModel';

export type Direction = 'references'|'citations';
export interface RecordItem {
  title:string; year:number|null; doi:string;
  work_id?:string; page?:number|null; text?:string;
}
export interface CitationPage {
  items: RecordItem[];
  seed?: RecordItem;
  total: number;
  next_page: number|null;
  truncated?: boolean;
}
export interface Citation extends RecordItem {
  localId?:string;
  proof?:Source;
}

function doiKey(value:unknown) {
  return String(value || '').trim().toLowerCase().replace(/^(?:https?:\/\/(?:dx\.)?doi\.org\/|doi:\s*)/,'');
}

function titleKey(value:string) {
  const key=value.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]/gu,'');
  return key.length>=18 || (key.match(/\p{Script=Han}/gu)||[]).length>=8 ? key : '';
}

function compatible(a:RecordItem,b:RecordItem) {
  return (!a.doi || !b.doi || a.doi===b.doi)
    && (!a.year || !b.year || Math.abs(a.year-b.year)<=1);
}

// Do not infer edges from topic similarity or discard records outside the user's interest.
export function combineCitations(seed:Paper, direction:Direction, result:Suggestions,
  pdf:RecordItem[], online:RecordItem[], library:Document[]=[]):Citation[] {
  const byDoi=new Map<string,Citation>(), byWork=new Map<string,Citation>();
  const byTitle=new Map<string,Citation[]>();
  const out:Citation[]=[];
  function add(input:Citation) {
    const item={...input,doi:doiKey(input.doi)};
    const key=titleKey(item.title);
    const sameTitle=key ? (byTitle.get(key)||[]).filter(r=>compatible(r,item)) : [];
    let row=(item.work_id && byWork.get(item.work_id)) || (item.doi && byDoi.get(item.doi))
      || (sameTitle.length===1 ? sameTitle[0] : undefined);
    if (!row) {
      row=item;
      out.push(row);
    } else {
      if (item.title && (item.work_id || !row.title)) row.title=item.title;
      row.year??=item.year;
      row.doi||=item.doi;
      row.work_id??=item.work_id;
      row.text??=item.text;
      row.page??=item.page;
      row.localId??=item.localId;
      row.proof??=item.proof;
    }
    if (row.work_id) byWork.set(row.work_id,row);
    if (row.doi) byDoi.set(row.doi,row);
    if (key) {
      const matches=byTitle.get(key)||[];
      if (!matches.includes(row)) byTitle.set(key,[...matches,row]);
    }
  }
  pdf.forEach(add);
  online.forEach(add);
  const papers=new Map(result.papers.map(p=>[p.id,p]));
  const kind=direction==='references'?'foundation':'followup';
  for (const rec of result.recommendations) {
    const link=rec.signals?.find(s=>s.origin===seed.id && s.kind===kind);
    const paper=papers.get(rec.id);
    if (link && paper && rec.id!==seed.id) add({title:paper.title,year:paper.year,doi:paper.doi,
      localId:paper.id,proof:link.proofs[0]});
  }
  // Only exact identifiers or an unambiguous long title can attach a library shortcut.
  for(const {id,metadata} of library) {
    if (id===seed.id || metadata.searchable===false) continue;
    const doi=doiKey(metadata.doi), title=String(metadata.title || ''), year=Number(metadata.year)||null;
    const candidates=byTitle.get(titleKey(title))?.filter(r=>compatible(r,{title,doi,year}));
    const row=(doi && byDoi.get(doi)) || (candidates?.length===1 && candidates[0]);
    if (row && !row.localId) row.localId=id;
  }
  return out;
}

export function citationQuery(row:RecordItem) {
  return row.title.length>=2 && row.title.length<=500 ? row.title : row.doi;
}

export function rankVersions(papers:OnlinePaper[], query:string, doi?:string) {
  const expected=doiKey(doi);
  const name=(s:string)=>s.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]/gu,'');
  const label=name(query);
  // A matching title can also be a preprint or another work with the same name.
  return papers.map(paper=>{
    const match=expected && expected===doiKey(paper.doi)?'DOI 一致':
      label && label===name(paper.title)?'题名一致':'其他候选';
    return {paper,match,priority:match==='DOI 一致'?0:match==='题名一致'?1:2};
  }).sort((a,b)=>a.priority-b.priority);
}
