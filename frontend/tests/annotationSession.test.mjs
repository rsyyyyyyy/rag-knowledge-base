import test from 'node:test';
import assert from 'node:assert/strict';
import { annotationSession } from '../src/components/annotationSession.ts';

const draft = { page_index: 0, rects: [[0,0,0.1,0.1]], kind:'highlight', color:'#facc15', quote:'example', note:'' };

function setup() {
  const data = new Map();
  const view = { items: [], errors: [] };
  let seq = 0;
  const storage = {
    async create(doc, version, item) {
      const id = 'server-' + ++seq;
      const record = { ...item, document_id:doc, version_id:version, id };
      data.set(id,record);
      return record;
    },
    async update(doc,id,patch) {
      assert.ok(data.has(id));
      data.set(id,{...data.get(id),...patch});
      return data.get(id);
    },
    async remove(doc,id) { assert.ok(data.delete(id)); },
  };
  const marks = annotationSession('paper','v1',storage,(items,undo) => Object.assign(view,{items,undo}), e=>view.errors.push(e));
  return { data, view, marks, storage, settle:()=>Promise.all([...marks.pending]) };
}

test('undo a pending creation without waiting for server ID', async () => {
  const {marks,storage,view,data,settle}=setup();
  const save=storage.create;
  let finish;
  storage.create=(...args)=>new Promise(resolve=>{ finish=()=>resolve(save(...args)); });
  marks.create(draft);
  assert.equal(view.items.length,1);
  marks.undo();
  assert.equal(view.items.length,0);
  finish();
  await settle();
  assert.equal(data.size,0);
  assert.equal(view.errors.length,0);
});

test('rapid edits persist and undo targets the new server ID after restore',async()=>{
  const {marks,view,data,settle}=setup();
  marks.create(draft);
  const id=view.items[0].id;
  marks.update(id,{...draft,note:'a'});
  marks.update(id,{...draft,note:'b'});
  await settle();
  assert.equal(data.get('server-1').note,'b');
  marks.remove(id);
  await settle();
  marks.undo();
  await settle();
  assert.equal(data.get('server-2').note,'b');
  marks.undo();
  await settle();
  assert.equal(data.get('server-2').note,'a');
  assert.equal(view.errors.length,0);
});

test('sidebar edits, clearing and undo preserve underline geometry and color', async () => {
  const {marks, data, storage, view, settle} = setup();
  marks.create({...draft, kind:'underline', color:'#9333ea'});
  await settle();
  const id = view.items[0].id;
  const writes = [];
  const update = storage.update;
  storage.update = (doc, key, patch) => {
    writes.push(patch);
    return update(doc, key, patch);
  };
  marks.update(id, {note:'第一行\n第二行'});
  await settle();
  marks.update(id, {note:''});
  await settle();
  marks.undo();
  await settle();
  assert.deepEqual(writes, [{note:'第一行\n第二行'}, {note:''}, {note:'第一行\n第二行'}]);
  assert.equal(data.get('server-1').kind, 'underline');
  assert.equal(data.get('server-1').color, '#9333ea');
  assert.deepEqual(data.get('server-1').rects, draft.rects);
});

test('failed mutations roll back only the affected mark',async()=>{
  const {marks,storage,view,settle}=setup();
  marks.load([{ ...draft,id:'original' }]);
  storage.update=storage.remove=storage.create=async()=>{ throw Error('offline'); };
  marks.create(draft);
  marks.update('original',{...draft,note:'edited'});
  await settle();
  assert.equal(view.items.length,1);
  assert.equal(view.items[0].note,'');
  marks.remove('original');
  await settle();
  assert.equal(view.items[0].id,'original');
  assert.equal(view.undo,false);
  assert.equal(view.errors.length,3);
});