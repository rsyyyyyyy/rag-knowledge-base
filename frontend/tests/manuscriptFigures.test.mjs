import assert from 'node:assert/strict';
import test from 'node:test';
import { figureMarkdown, manuscriptFigures, prepareWordFigures } from '../src/components/manuscriptFigures.ts';
import { layoutArchitecture, tikzSource } from '../src/components/architectureLayout.ts';
import { appendSection, latex } from '../src/components/manuscript.ts';

const code = 'flowchart TD\n    N1["输入"]\n    N2["Encoder_A"]\n    N3["编码器 B"]\n    N4["融合"]\n    N1 --> N2\n    N1 --> N3\n    N2 --> N4\n    N3 --> N4';
const fence = (lang, body) => ['\x60\x60\x60' + lang, body, '\x60\x60\x60'].join('\n');
const mermaid = fence('mermaid', code);
const graph = layoutArchitecture(code);

test('legacy and newly inserted blocks round trip without losing branches or surrounding prose', () => {
  const first = { body: '## 方法\n\n' + mermaid + '\n\n原文引用 [1](#evidence-1)', sources: [] };
  const draft = appendSection(first, { body: figureMarkdown(graph), sources: [] });
  const figures = manuscriptFigures(draft.body.replaceAll('\n','\r\n'));
  assert.deepEqual(figures.map(f => f.graph), [graph,graph]);
  assert.equal(figures[0].first, 3);
  assert.equal(figures[0].last, 13);
  const {markdown, images} = prepareWordFigures(draft.body, 'NEXUSFIGURE1END');
  assert.equal(markdown, '## 方法\n\n' + images[0].marker + '\n\n原文引用 [1](#evidence-1)\n\n' + images[1].marker);
  assert.notEqual(images[0].marker, images[1].marker);
  assert.notEqual(images[0].marker, 'NEXUSFIGURE1END');
});

test('both previous TikZ variants can be previewed as graphs', () => {
  const old = ['% Compile with XeLaTeX', '\\begin{tikzpicture}', '\\node[box]  (N1) {Input};',
    '\\node[box] [below=8mm of N1] (N2) {Output};','\\draw[->,thick] (N1) to[] (N2);',
    '\\end{tikzpicture}'].join('\n');
  assert.equal(manuscriptFigures(fence('latex', old))[0].graph.edges.length, 1);
  const [figure] = manuscriptFigures(fence('latex', tikzSource(graph)));
  assert.deepEqual(figure.graph, graph);
});

test('unsupported diagrams and ordinary code remain untouched, including nested examples', () => {
  for (const body of [fence('python',code), fence('mermaid',code + '\nN4 --> N8'),
    fence('mermaid',code + '\nother --> text'), fence('latex','\\input{file}'),
    mermaid.slice(0, -3), ['~~~~markdown', mermaid, '~~~~'].join('\n')]) {
    assert.deepEqual(prepareWordFigures(body, '测试'), {markdown: body, images: []});
  }
});

test('LaTeX uses rebuilt TikZ and never executes text supplied in the diagram', () => {
  const body = '## 开始\n' + mermaid.replace('输入','\\input{bad}') + '\n## 后续\n正文';
  const tex = latex('论文', {body,sources:[]}, []);
  assert.match(tex, /开始[\s\S]*\\begin\{tikzpicture\}[\s\S]*\\end\{tikzpicture\}[\s\S]*后续/);
  assert.doesNotMatch(tex, /flowchart|\\input\{bad\}/);
});
