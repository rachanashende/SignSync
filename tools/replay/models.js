// Model adapters for tools/replay_takes.js.
// Every adapter has the same shape, so the real model can replace the mock:
//   { name, labels, predict(features: Float32Array(60*149)) -> Promise<number[40]>, dispose() }
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';

const require = createRequire(import.meta.url);
const SLOTS = 60;
const FEATURES = 149;
const CLASSES = 40;
// labels_sha256 from handoff/.../model_contract.json
const LABELS_SHA256 = '3c319a5129d435a54dd9f5e0d99a17c29552bcd8a6b1488f8c815c254555329c';

export function loadLabels(file) {
  const bytes = readFileSync(file);
  const labels = JSON.parse(bytes.toString('utf8'));
  const names = labels.index_to_class;
  if (!Array.isArray(names) || names.length !== CLASSES
    || names.some((name, i) => labels.class_to_index?.[name] !== i)) {
    throw new Error(`${file}: invalid label mapping`);
  }
  const sha256 = createHash('sha256').update(bytes).digest('hex');
  return { labels, sha256, matchesContract: sha256 === LABELS_SHA256 };
}

// FAKE model: a deterministic softmax that depends on the input bytes.
// It exercises the plumbing and timing only; its "predictions" mean nothing.
export function mockModel(labels, { peak = 0.8 } = {}) {
  return {
    name: `mock (fake output, peak ${peak})`,
    labels,
    async predict(features) {
      const digest = createHash('sha256').update(Buffer.from(features.buffer, features.byteOffset, features.byteLength)).digest();
      const top = digest[0] % CLASSES;
      const rest = (1 - peak) / (CLASSES - 1);
      return Array.from({ length: CLASSES }, (_, i) => (i === top ? peak : rest));
    },
    dispose() {},
  };
}

// Real TF.js GraphModel from a folder holding model.json, its group1-shard*.bin
// files and labels.json, using the same vendored TF.js 4.22.0 as the extension.
// PROVISIONAL: untested until the model files are available on this machine.
export async function graphModel(dir, { tfPath = '../../extension/vendor/tfjs/tf.min.js' } = {}) {
  const tf = require(tfPath);
  await tf.setBackend('cpu');
  const { labels, matchesContract } = loadLabels(path.join(dir, 'labels.json'));
  if (!matchesContract) throw new Error('labels.json does not match the frozen labels hash');

  const modelJson = JSON.parse(readFileSync(path.join(dir, 'model.json'), 'utf8'));
  const weightSpecs = [];
  const buffers = [];
  for (const group of modelJson.weightsManifest) {
    weightSpecs.push(...group.weights);
    for (const shard of group.paths) buffers.push(readFileSync(path.join(dir, shard)));
  }
  const all = Buffer.concat(buffers);
  const weightData = all.buffer.slice(all.byteOffset, all.byteOffset + all.byteLength);
  const model = await tf.loadGraphModel({
    load: async () => ({ ...modelJson, weightSpecs, weightData }),
  });

  const input = model.inputs[0];
  if (model.inputs.length !== 1 || input.dtype !== 'float32'
    || JSON.stringify(input.shape) !== JSON.stringify([-1, SLOTS, FEATURES])) {
    throw new Error(`incompatible GraphModel input: ${JSON.stringify(model.inputs)}`);
  }

  return {
    name: `GraphModel ${dir} (tfjs ${tf.version.tfjs}, ${tf.getBackend()})`,
    labels,
    tf,
    async predict(features) {
      const x = tf.tensor(features, [1, SLOTS, FEATURES], 'float32');
      let y;
      try {
        y = await model.executeAsync({ landmarks: x }, 'Identity:0');
        if (JSON.stringify(y.shape) !== JSON.stringify([1, CLASSES])) {
          throw new Error(`unexpected output shape ${JSON.stringify(y.shape)}`);
        }
        return Array.from(await y.data());
      } finally {
        x.dispose();
        if (y) y.dispose();
      }
    },
    dispose() { model.dispose(); },
  };
}
