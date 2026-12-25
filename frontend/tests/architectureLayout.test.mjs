import test from 'node:test';
import assert from 'node:assert/strict';
import { layoutArchitecture, edgePath, tikzSource } from '../src/components/architectureLayout.ts';

const code = `flowchart TD
    N1["文本输入"]
    N2["音频输入"]
    N3["视频输入"]
    N4["BERT 文本特征"]
    N5["WavLM 音频特征"]
    N6["ViT 视频特征"]
    N7["统一特征空间对齐"]
    N8["注意力一致性建模"]
    N9["跨模态差异建模"]
    N10["动态融合"]
    N11["意图分类器"]
    N12["意图类别"]
    N1 --> N4
    N2 --> N5
    N3 --> N6
    N4 --> N7
    N5 --> N7
    N6 --> N7
    N7 --> N8
    N7 --> N9
    N8 --> N10
    N9 --> N10
    N10 --> N11
    N11 --> N12`;

test('three parallel encoders and two reasoning branches align by connectivity', () => {
  const { nodes, edges } = layoutArchitecture(code);
  assert.equal(nodes.length, 12);
  assert.equal(edges.length, 12);
  const n = i => nodes.find(node => node.id === 'N' + i);
  for (const i of [1,2,3]) {
    assert.equal(n(i).y, n(1).y);
    assert.equal(n(i + 3).y, n(4).y);
    assert.equal(n(i).x, n(i + 3).x);
  }
  assert.equal(n(8).y, n(9).y);
  assert.equal(n(10).role, 'merge');
  assert.equal(n(12).role, 'output');
  assert.equal(new Set(edges.filter(e => e.to === 'N7').map(e => e.points.at(-1).x)).size, 3);
  assert.equal(new Set(edges.filter(e => e.from === 'N7').map(e => e.points[0].x)).size, 2);
  for (const node of nodes) for (const other of nodes) {
    if (node !== other) assert.ok(Math.abs(node.x - other.x) >= (node.width + other.width) / 2 ||
      Math.abs(node.y - other.y) >= (node.height + other.height) / 2);
  }
});

test('long labels, skip links, cycles, duplicate edges and unconnected nodes', () => {
  const graph = layoutArchitecture(code.replace('文本输入', '输入'.repeat(25)) +
    '\n N13["未连接"]\n N1 --> N4\n N1 --> N10\n N11 --> N7');
  assert.equal(graph.nodes[0].lines.join(''), '输入'.repeat(25));
  assert.equal(graph.nodes.at(-1).role, 'isolated');
  assert.equal(graph.edges.length, 14);
  assert.ok(graph.edges.find(e => e.from === 'N1' && e.to === 'N10').points.length > 3);
  for (const { points } of graph.edges) {
    assert.doesNotMatch(edgePath(points), /NaN|undefined/);
    for (const p of points) assert.ok(p.x >= 0 && p.x <= graph.width && p.y >= 0 && p.y <= graph.height);
  }
  assert.throws(() => layoutArchitecture(code + '\nN1 --> N99'), /不完整/);
});

test('API TikZ nodes and directed links use the same layered geometry in exported scripts', () => {
  const graph = layoutArchitecture([
    '\\node[box]  (N1) {A\\_1};',
    '\\node[box] [below=8mm of N1] (N2) {B};',
    '\\node[box] [below=8mm of N2] (N3) {融合};',
    '\\draw[->,thick] (N1) to[bend left=35] (N3);',
    '\\draw[->,thick] (N2) to[] (N3);',
  ].join('\n'));
  assert.equal(graph.nodes[0].label, 'A_1');
  assert.equal(graph.nodes[0].y, graph.nodes[1].y);
  assert.equal(graph.nodes[2].y > graph.nodes[1].y, true);
  const script = tikzSource(graph);
  assert.ok(script.includes('A\\_1'));
  assert.doesNotMatch(script, /below=|NaN/);
  assert.equal(script.match(/\\draw/g).length, 2);
  assert.equal(script.match(/ at \(/g).length, 3);
});
