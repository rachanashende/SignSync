// SYNTHETIC TF.js GraphModel for testing tools/run_part_b.js and the graph:<dir> adapter
// before the real model files exist. Same interface as the real export: input "landmarks"
// [-1,60,149] float32, output node Identity:0 [batch,40], three group1-shard*.bin files.
// Graph: mean over time -> MatMul with fixed random weights -> Softmax (or raw logits).
// Its predictions are meaningless.
import { copyFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';

const LABELS = new URL('../handoff/isolated_word_v1/final_20261204_55a1/labels.json', import.meta.url);
const dim = (...sizes) => ({ dim: sizes.map((s) => ({ size: String(s) })) });
const constNode = (name, dtype, shape) => ({
  name, op: 'Const',
  attr: { dtype: { type: dtype }, value: { tensor: { dtype, tensorShape: dim(...shape) } } },
});

export function writeFakeGraphModel(dir, { softmax = true, seed = 1 } = {}) {
  const nodes = [
    { name: 'landmarks', op: 'Placeholder', attr: { dtype: { type: 'DT_FLOAT' }, shape: { shape: dim(-1, 60, 149) } } },
    constNode('axis', 'DT_INT32', [1]),
    { name: 'mean', op: 'Mean', input: ['landmarks', 'axis'], attr: { T: { type: 'DT_FLOAT' }, Tidx: { type: 'DT_INT32' }, keep_dims: { b: false } } },
    constNode('W', 'DT_FLOAT', [149, 40]),
    { name: 'logits', op: 'MatMul', input: ['mean', 'W'], attr: { T: { type: 'DT_FLOAT' }, transpose_a: { b: false }, transpose_b: { b: false } } },
  ];
  if (softmax) nodes.push({ name: 'probs', op: 'Softmax', input: ['logits'], attr: { T: { type: 'DT_FLOAT' } } });
  nodes.push({ name: 'Identity', op: 'Identity', input: [softmax ? 'probs' : 'logits'], attr: { T: { type: 'DT_FLOAT' } } });

  // weights: axis (int32 [1] = 1), then W (float32 [149,40]) from a small LCG
  const W = new Float32Array(149 * 40);
  let s = seed;
  for (let i = 0; i < W.length; i++) {
    s = (s * 1103515245 + 12345) % 2 ** 31;
    W[i] = (s / 2 ** 31 - 0.5) * 4;
  }
  const bytes = Buffer.concat([Buffer.from(new Int32Array([1]).buffer), Buffer.from(W.buffer)]);
  const cut = [0, 8000, 16000, bytes.length];
  const paths = [1, 2, 3].map((i) => `group1-shard${i}of3.bin`);
  paths.forEach((p, i) => writeFileSync(path.join(dir, p), bytes.subarray(cut[i], cut[i + 1])));

  writeFileSync(path.join(dir, 'model.json'), JSON.stringify({
    format: 'graph-model',
    generatedBy: 'SignSync synthetic test fixture',
    convertedBy: null,
    modelTopology: { node: nodes, library: {}, versions: { producer: 1 } },
    weightsManifest: [{ paths, weights: [
      { name: 'axis', shape: [1], dtype: 'int32' },
      { name: 'W', shape: [149, 40], dtype: 'float32' },
    ] }],
  }));
  copyFileSync(LABELS, path.join(dir, 'labels.json'));
  return dir;
}
