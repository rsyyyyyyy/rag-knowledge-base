import test from 'node:test';
import assert from 'node:assert/strict';
import {combineCitations,citationQuery,rankVersions} from '../src/components/citationModel.ts';

const seed={id:'a'};
const b={id:'b',title:'An analysis of satellite time series',year:2025,doi:'10.1234/one'};
const c={id:'c',title:'Long term observations of ocean temperatures',year:2026,doi:''};
const result={papers:[seed,b,c],recommendations:[
  {id:'b',signals:[{kind:'foundation',origin:'a',proofs:[{page_index:5}]}]},
  {id:'c',signals:[{kind:'followup',origin:'a',proofs:[]},{kind:'foundation',origin:'other'}]},
]};

test('references merge the PDF, remote title and library proof, preserving direction',()=>{
 const pdf=[{title:'An analysis of satellite time-series',text:'full entry',page:5,year:2025}];
 const pub=[{title:b.title,doi:'https://doi.org/10.1234/ONE',work_id:'W1'}];
 const rows=combineCitations(seed,'references',result,pdf,pub);
 assert.equal(rows.length,1);
 assert.equal(rows[0].work_id,'W1');
 assert.equal(rows[0].localId,'b');
 assert.equal(rows[0].proof.page_index,5);
 assert.equal(rows[0].text,'full entry');
 assert.equal(citationQuery(rows[0]),b.title);
 assert.deepEqual(combineCitations(seed,'citations',result,[],[]).map(r=>r.localId),['c']);
});

test('keep conflicting DOIs, short homonyms and unknown titles separate',()=>{
 const rows=combineCitations(seed,'references',result,[
   {title:'MRI'}, {title:'MRI'}, {title:'',text:'uncertain raw entry'}],
   [{...b,doi:'10.1234/different',work_id:'W8'},{...b,work_id:'W9'},{...b,work_id:'W9'}]);
 assert.equal(rows.length,5);
 assert.equal(citationQuery(rows[2]),'');
 assert.equal(rows[3].localId,undefined);
 assert.equal(rows[4].localId,'b');
});

test('results outside recommendation scope can open a local copy by DOI',()=>{
 const rows=combineCitations(seed,'citations',result,[],[{...b,work_id:'W1'}],
   [{id:'new',metadata:{doi:b.doi}}]);
 assert.equal(rows[0].localId,'new');
 assert.equal(citationQuery({title:'',doi:b.doi}),b.doi);
});

test('full-text lookup prioritizes DOI, distinguishes title-only matches and similar candidates',()=>{
  const versions=rankVersions([c,{...b,doi:'10.9999/preprint'},{...b,doi:'https://doi.org/10.1234/one'}],b.title,b.doi);
  assert.deepEqual(versions.map(v=>v.match),['DOI 一致','题名一致','其他候选']);
  assert.equal(rankVersions([{title:'Unrelated',doi:null}],b.title)[0].match,'其他候选');
});
