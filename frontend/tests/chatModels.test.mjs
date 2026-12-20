import test from 'node:test';
import assert from 'node:assert/strict';
import { chatOptions, chooseChatModel } from '../src/components/chatModels.ts';

test('unconfigured providers always have a setup entry, including on older servers', () => {
  const options = chatOptions([{provider:'qwen',id:'qwen:qwen-plus',configured:false}]);
  assert.equal(options[0].provider,'deepseek');
  assert.ok(options.some(m=>m.provider==='custom'));
  assert.equal(chooseChatModel(options,null),null);
  assert.equal(chooseChatModel(options,'qwen:qwen-plus'),null);
});

test('prefer DeepSeek on first use, respect an explicit choice, never replace a vanished model', () => {
  const options = chatOptions([
    {provider:'custom', id:'custom:test', configured:true},
    {provider:'deepseek', id:'deepseek-flash', configured:true},
  ]);
  assert.equal(chooseChatModel(options,null),'deepseek-flash');
  assert.equal(chooseChatModel(options,'custom:test'),'custom:test');
  assert.equal(chooseChatModel(options,'openai:expired'),null);
  assert.equal(options.filter(m=>m.provider==='deepseek').length,1);
});
