import test from 'node:test';
import assert from 'node:assert/strict';
import { annotationHitTest } from '../src/components/annotationHitTest.ts';
import { readUnderlineColor, rememberUnderlineColor } from '../src/components/underlineColors.ts';

function pointer(x, y, page = 2, zoom = 1) {
  return {
    target: { closest: () => page ? {
      dataset: { pdfPage: String(page) },
      getBoundingClientRect: () => ({ left: 25, top: 120, width: 600 * zoom, height: 1000 * zoom }),
    } : null },
    clientX: 25 + x * zoom, clientY: 120 + y * zoom,
  };
}

test('hover uses the rendered underline, skips blank annotations and preserves PDF columns', () => {
  const line = { id:'u', page_index:1, kind:'underline', note:'正文批注',
    rects:[[.1,.2,.22,.22], [.225,.2,.38,.22], [.62,.2,.76,.22]] };
  const blank = { ...line, id:'h', note:'  ', kind:'highlight' };
  const hit = annotationHitTest([line, blank]);
  assert.equal(hit(pointer(100,210)).annotation.id,'h');
  assert.equal(hit(pointer(100,210), true).annotation.id,'u');
  assert.equal(hit(pointer(134,210,2,1.6), true).annotation.id,'u');
  assert.equal(hit(pointer(150,221), true).annotation.id,'u');
  assert.equal(hit(pointer(150,223), true), undefined);
  assert.equal(hit(pointer(300,210), true), undefined);
  assert.equal(hit(pointer(100,210,1), true), undefined);
  assert.equal(hit(pointer(100,210,null), true), undefined);
  assert.equal(annotationHitTest([blank])(pointer(100,210), true), undefined);
});

test('underline preference survives reopening and tolerates invalid or blocked storage', () => {
  const original = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  let saved;
  try {
    Object.defineProperty(globalThis, 'localStorage', { configurable:true, value:{
      getItem: () => saved, setItem: (_, color) => { saved = color; },
    }});
    assert.equal(readUnderlineColor(), '#2563eb');
    rememberUnderlineColor('#9333ea');
    assert.equal(readUnderlineColor(), '#9333ea');
    saved = 'bad';
    assert.equal(readUnderlineColor(), '#2563eb');
    Object.defineProperty(globalThis, 'localStorage', { configurable:true, get: () => { throw Error('blocked'); } });
    assert.doesNotThrow(() => rememberUnderlineColor('#9333ea'));
    assert.equal(readUnderlineColor(), '#2563eb');
  } finally {
    if (original) Object.defineProperty(globalThis, 'localStorage', original);
    else delete globalThis.localStorage;
  }
});
