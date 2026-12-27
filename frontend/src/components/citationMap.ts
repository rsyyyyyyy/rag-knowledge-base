import type { Source } from '../services/api';

export const layers = {
  citation: { title: '直接引用', hint: '箭头从引用论文指向被引用的论文。' },
  coupling: { title: '共同参考', hint: '连线数字表示两篇论文都引用过的文献数量，不代表两篇论文互相引用。' },
  cocited: { title: '共同被引', hint: '连线数字表示所选论文中，同时引用这两篇的其他论文数量。' },
} as const;
export type Layer = keyof typeof layers;
export type Evidence = {
  title: string; doi: string; method: string; proof: Source; other_proof?: Source; witness_id?: string;
};
export type CitationLink = {source:string; target:string; kind:Layer; evidence:Evidence[]};
export type Bibliography = {
  papers: {id:string; version_id:string; reference_count:number}[];
  links: CitationLink[];
};
export type Pair = CitationLink & {key:string; reciprocal:boolean};

export function groupCitations(data:Bibliography) {
  const result: Record<Layer,Pair[]> = {citation:[], coupling:[], cocited:[]};
  const versions = new Map(data.papers.map(p=>[p.id,p.version_id]));
  const valid = (proof: Source | undefined, owner: string) => !!proof?.excerpt && proof.id===owner &&
    !!versions.get(owner) && (proof.document_version_id || proof.version_id)===versions.get(owner);
  for (const link of data.links) {
    const {source,target,kind} = link;
    if (!Object.hasOwn(layers,kind) || source===target || !versions.has(source) || !versions.has(target)) continue;
    const evidence = link.evidence.filter(e => {
      if (kind==='citation') return valid(e.proof,source);
      if (kind==='coupling') return valid(e.proof,source) && valid(e.other_proof,target);
      const w=e.witness_id;
      return !!w && w!==source && w!==target && valid(e.proof,w) && valid(e.other_proof,w);
    });
    if (!evidence.length) continue;
    const key=JSON.stringify([kind,...[source,target].sort()]);
    const prior=result[kind].find(row=>row.key===key);
    if (!prior) result[kind].push({...link,evidence,key,reciprocal:false});
    else if (kind==='citation' && prior.source!==source && !prior.reciprocal) {
      prior.reciprocal=true;
      prior.evidence.push(...evidence);
    }
  }
  for (const pairs of Object.values(result)) pairs.sort((a,b)=>b.evidence.length-a.evidence.length);
  return result;
}

export const touches = (pair:Pair, id:string) => pair.source===id || pair.target===id;
type Group = {nodes:string[]; pairs:Pair[]};

// Direction matters for arrows, not for deciding which papers belong together.
export function mapScope(pairs:Pair[], ids:string[]) {
  const adjacent = new Map(ids.map(id=>[id,new Set<string>()]));
  const visible = pairs.filter(p=>adjacent.has(p.source) && adjacent.has(p.target));
  for (const p of visible) {
    adjacent.get(p.source)!.add(p.target);
    adjacent.get(p.target)!.add(p.source);
  }
  const groups:Group[] = [];
  const isolated:string[] = [];
  const seen = new Set<string>();
  for (const id of adjacent.keys()) {
    if (seen.has(id)) continue;
    if (!adjacent.get(id)!.size) { isolated.push(id); continue; }
    const members = new Set([id]);
    for (const node of members) {
      seen.add(node);
      for (const other of adjacent.get(node)!) members.add(other);
    }
    const edges = visible.filter(p=>members.has(p.source));
    groups.push({nodes:orderPapers([...adjacent.keys()].filter(k=>members.has(k)),edges),pairs:edges});
  }
  groups.sort((a,b)=>b.nodes.length-a.nodes.length);
  return {groups,isolated,visible,nodes:groups.flatMap(g=>g.nodes)};
}

// At most six papers. Prefer source before target even in the presence of
// cycles, then shorten arcs. Preserve the input order on ties.
function orderPapers(ids:string[], pairs:Pair[]) {
  let best = ids, score = Infinity;
  const order:string[] = [];
  function visit() {
    if (order.length < ids.length) {
      for (const id of ids) if (!order.includes(id)) {
        order.push(id);
        visit();
        order.pop();
      }
      return;
    }
    let cost = 0;
    for (const p of pairs) {
      const span = order.indexOf(p.target) - order.indexOf(p.source);
      if (p.kind==='citation' && !p.reciprocal && span<0) cost += 100;
      cost += Math.abs(span);
    }
    if (cost < score) { score = cost; best = [...order]; }
  }
  visit();
  return best;
}

// Two-page arc layout. Only alternating endpoints (a < c < b < d)
// force a crossing on the same side. Search the two sides once per group,
// fixing the first edge to remove mirror images (at most 2^14 assignments).
function splitArcs({nodes,pairs}:Group) {
  const arcs = pairs.map(pair=>{
    const a=nodes.indexOf(pair.source), b=nodes.indexOf(pair.target);
    return {pair,a,b,lo:Math.min(a,b),hi:Math.max(a,b),span:Math.abs(a-b)};
  });
  const conflicts:[number,number][] = [];
  for (let i=0;i<arcs.length;i++) for (let j=0;j<i;j++) {
    const [s,t] = arcs[i].lo < arcs[j].lo ? [arcs[i],arcs[j]] : [arcs[j],arcs[i]];
    if (s.lo<t.lo && t.lo<s.hi && s.hi<t.hi) conflicts.push([i,j]);
  }
  let best = 0, score = Infinity;
  const load = Array<number>(nodes.length).fill(0);
  const assignments = 2 ** (arcs.length-1);
  for (let mask=0;mask<assignments;mask++) {
    let cost=0;
    for (const [i,j] of conflicts) if (((mask>>i) & 1)===((mask>>j) & 1)) cost+=1000;
    if (cost>=score) continue;
    load.fill(0);
    let balance=0;
    arcs.forEach(({a,b},i)=>{
      const side=(mask>>i)&1 ? 1 : -1;
      balance+=side;
      load[a]+=side;
      load[b]+=side;
    });
    cost += balance**2 + load.reduce((n,v)=>n+v*v,0);
    if (cost<score) { score=cost; best=mask; }
  }
  return arcs.map((arc,i)=>({...arc,side:(best>>i)&1 ? 1 : -1}));
}

type Point = {x:number;y:number};
type Route = {pair:Pair; d:string; x:number;y:number; start:Point;end:Point};
const xy=(p:Point)=>p.x+' '+p.y;
export const cardHeight=60;

export function mapGeometry(scope:ReturnType<typeof mapScope>, width:number) {
  const centers = new Map<string,Point>();
  const paths:Route[] = [];
  const dividers:number[] = [];
  const count = Math.max(2,...scope.groups.map(g=>g.nodes.length));
  const horizontal = count===2 || width >= count*135+20;
  const boxWidth = horizontal ? Math.min(184, Math.floor((width-20)/count)-(count===2?62:19))
    : Math.min(172,Math.round(width*.34));
  let height=0;
  for (const group of scope.groups) {
    if (height) dividers.push(height);
    const {nodes,pairs}=group;
    if (nodes.length===2) {
      const pair=pairs[0];
      const x = Math.max(16+boxWidth/2,width*.24);
      const row = scope.groups.length===1 ? 200 : 114;
      const y=height+row/2;
      centers.set(pair.source,{x,y});
      centers.set(pair.target,{x:width-x,y});
      const start={x:x+boxWidth/2+3,y}, end={x:width-start.x,y};
      paths.push({pair,start,end,x:width/2,y,d:'M '+xy(start)+' L '+xy(end)});
      height+=row;
      continue;
    }
    const arcs=splitArcs(group);
    const vertical=!horizontal;
    const step = vertical ? 78 : Math.min(258,(width-20)/nodes.length);
    const along = (i:number) => (i-(nodes.length-1)/2)*step;
    const reach = Math.max(...arcs.map(a=>a.span));
    const clearance = vertical ? Math.min((width-boxWidth)/2-24,reach*47+30) : Math.min(158,reach*33+28);
    const depth = (span:number) => clearance*(span+0.4)/(reach+0.4);
    const row = vertical ? step*nodes.length+10 : cardHeight+clearance*2+44;
    const point = (u:number,v:number) => ({
      x:width/2+(vertical?v:u), y:height+row/2+(vertical?u:v),
    });
    nodes.forEach((id,i)=>centers.set(id,point(along(i),0)));

    // Give incident arcs individual ports. Nested arcs wrap the shorter
    // ones; the left and right neighbours must not share a port.
    function port(index:number,other:number,side:number) {
      const peers=arcs.filter(e=>e.side===side && (e.a===index || e.b===index))
        .map(e=>e.a===index ? e.b:e.a)
        .sort((a,b)=>Number(a>index)-Number(b>index)||b-a);
      const offset = peers.indexOf(other)-(peers.length-1)/2;
      return along(index)+offset*(vertical?10:18);
    }
    for (const {a,b,pair,side,span} of arcs) {
      const u=port(a,b,side), v=port(b,a,side);
      const base=side*((vertical?boxWidth:cardHeight)/2+3);
      const rise=side*depth(span);
      const start=point(u,base),end=point(v,base);
      const high=base+rise*4/3;
      const d='M '+xy(start)+' C '+xy(point(u,high))+' '+xy(point(v,high))+' '+xy(end);
      paths.push({pair,d,start,end,...point((u+v)/2,base+rise)});
    }
    height+=row;
  }
  return {height,boxWidth,centers,paths,dividers};
}
