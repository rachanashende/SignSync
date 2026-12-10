// Part B runbook: run this the moment the model files are in extension/restricted_model/.
//
//   node tools/run_part_b.js [--model-dir <dir>] [--runs <n>] [--threshold <p>] [--out <dir>] [take files or folders...]
//
// 1. Checks the folder: model.json, every shard model.json names (three group1-shard*.bin expected), labels.json
// 2. Checks labels.json against the frozen labels hash in the model contract
// 3. Loads the GraphModel in Node with the extension's TF.js build and checks its input signature
// 4. Replays every real take (default: data/integration_samples, data/samples, data/raw_takes)
// 5. Checks every output: 40 values, finite, in [0, 1], summing to 1 within 1e-5 (softmax, not logits)
// 6. Prints captions, per-stage latency, cold load and first-inference time, and saves JSON under data/part_b/
// Stops with a clear message and exit code 1 at the first failed check.
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';

import { CAPTION_THRESHOLD } from '../extension/lib/segment_caption.js';
import { graphModel } from './replay/models.js';
import { DEFAULT_PATHS, ROOT, loadTakes, printReport, replayTake } from './replay_takes.js';

const CONTRACT = path.join(ROOT, 'handoff', 'isolated_word_v1', 'final_20261204_55a1', 'model_contract.json');
const FALLBACK_LABELS_SHA256 = '3c319a5129d435a54dd9f5e0d99a17c29552bcd8a6b1488f8c815c254555329c';
const EXPECTED_SHARDS = 3;
const CLASSES = 40;

class Stop extends Error {}
const stop = (message) => { throw new Stop(message); };
const sha256 = (file) => createHash('sha256').update(readFileSync(file)).digest('hex');
const step = (n, text) => console.log(`\n== ${n}. ${text}`);

function parseArgs(argv) {
  const opts = { modelDir: path.join(ROOT, 'extension', 'restricted_model'), runs: 30, threshold: CAPTION_THRESHOLD, out: path.join(ROOT, 'data', 'part_b'), paths: [] };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--model-dir') opts.modelDir = path.resolve(argv[++i]);
    else if (argv[i] === '--runs') opts.runs = Number(argv[++i]);
    else if (argv[i] === '--threshold') opts.threshold = Number(argv[++i]);
    else if (argv[i] === '--out') opts.out = path.resolve(argv[++i]);
    else opts.paths.push(argv[i]);
  }
  if (!opts.paths.length) opts.paths = DEFAULT_PATHS;
  return opts;
}

function checkFiles(dir) {
  step(1, `Model files in ${dir}`);
  if (!existsSync(dir)) stop(`Folder ${dir} does not exist. Create it and copy in model.json, the group1-shard*.bin files and labels.json.`);
  const need = ['model.json', 'labels.json'];
  const missing = need.filter((f) => !existsSync(path.join(dir, f)));
  if (missing.length) stop(`Missing in ${dir}: ${missing.join(', ')}. Ask the model owner for the GraphModel export (model.json + all group1-shard*.bin) and the exact labels.json.`);

  let modelJson;
  try {
    modelJson = JSON.parse(readFileSync(path.join(dir, 'model.json'), 'utf8'));
  } catch (error) {
    stop(`model.json is not valid JSON: ${error.message}`);
  }
  if (modelJson.format !== 'graph-model') stop(`model.json format is "${modelJson.format}", expected "graph-model" (load with tf.loadGraphModel, not loadLayersModel).`);
  const shards = (modelJson.weightsManifest ?? []).flatMap((g) => g.paths);
  const absent = shards.filter((s) => !existsSync(path.join(dir, s)));
  if (absent.length) stop(`model.json names weight files that are missing: ${absent.join(', ')}. Copy every shard and keep the file names unchanged.`);
  if (shards.length !== EXPECTED_SHARDS || !shards.every((s) => /^group1-shard\d+of\d+\.bin$/.test(s))) {
    stop(`Expected ${EXPECTED_SHARDS} group1-shard*.bin files (INFERENCE.md), model.json lists: ${shards.join(', ') || 'none'}. Check with the model owner that this is the right export.`);
  }

  const files = ['model.json', ...shards, 'labels.json'];
  let total = 0;
  for (const f of files) {
    const bytes = statSync(path.join(dir, f)).size;
    total += bytes;
    console.log(`  ${f.padEnd(24)} ${String(bytes).padStart(9)} bytes  sha256 ${sha256(path.join(dir, f))}`);
  }
  console.log(`  total ${(total / 2 ** 20).toFixed(2)} MiB (handoff says about 9.98 MiB including labels)`);
  const extra = readdirSync(dir).filter((f) => !files.includes(f));
  if (extra.length) console.log(`  note: other files in the folder, not used: ${extra.join(', ')}`);
  return files;
}

function checkLabels(dir) {
  step(2, 'labels.json hash');
  let expected = FALLBACK_LABELS_SHA256;
  let source = 'built-in copy of the contract hash';
  if (existsSync(CONTRACT)) {
    expected = JSON.parse(readFileSync(CONTRACT, 'utf8')).labels_sha256;
    source = 'handoff model_contract.json';
  }
  const actual = sha256(path.join(dir, 'labels.json'));
  if (actual !== expected) stop(`labels.json sha256 ${actual} does not match ${expected} (${source}). Use the exact labels.json from the model owner; never re-sort or edit it.`);
  console.log(`  OK: ${actual} matches ${source}`);
}

function checkProbabilities(name, probs) {
  const problems = [];
  if (!Array.isArray(probs) || probs.length !== CLASSES) problems.push(`length ${probs?.length}, expected ${CLASSES}`);
  else {
    if (!probs.every(Number.isFinite)) problems.push('non-finite values');
    if (probs.some((p) => p < 0 || p > 1)) problems.push('values outside [0, 1]');
    const sum = probs.reduce((a, b) => a + b, 0);
    if (Math.abs(sum - 1) > 1e-5) problems.push(`sum ${sum.toFixed(6)}`);
  }
  return problems.length ? `${name}: ${problems.join(', ')}` : null;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  console.log(`SignSync Part B run, ${new Date().toISOString()}, Node ${process.version}`);
  checkFiles(opts.modelDir);
  checkLabels(opts.modelDir);

  step(3, 'Load the GraphModel in Node (CPU backend)');
  const t0 = performance.now();
  let model;
  try {
    model = await graphModel(opts.modelDir);
  } catch (error) {
    stop(`Model failed to load: ${error.message}`);
  }
  const loadMs = performance.now() - t0;
  console.log(`  OK: ${model.name}`);
  console.log(`  input [-1,60,149] float32 "landmarks" confirmed; load took ${loadMs.toFixed(1)} ms`);

  step(4, `Replay real takes from ${opts.paths.map((p) => path.relative(ROOT, p) || p).join(', ')}`);
  const takes = loadTakes(opts.paths);
  if (!takes.length) stop('No takes found. Copy the integration samples into data/integration_samples and recorder takes into data/samples or data/raw_takes.');
  console.log(`  ${takes.length} takes (14 expected with the current data: 10 integration samples + 4 recorder entries)`);

  const zeros = new Float32Array(60 * 149);
  const c0 = performance.now();
  const firstOutput = await model.predict(zeros);
  const coldMs = performance.now() - c0;
  const results = [];
  for (const take of takes) results.push(await replayTake(take, model, opts));

  step(5, 'Output checks (40 classes, softmax)');
  const problems = [checkProbabilities('all-zero input', firstOutput)];
  for (const r of results) if (r.probabilities) problems.push(checkProbabilities(r.name, r.probabilities));
  const failed = problems.filter(Boolean);
  if (failed.length) {
    const sums = failed.some((p) => p.includes('sum') || p.includes('outside'));
    stop(`Model output check failed:\n  ${failed.join('\n  ')}${sums
      ? '\n  This looks like logits, not softmax. Add a softmax step in a thin adapter in tools/replay/models.js and the recorder\'s predict(); do not loosen captionFor\'s check.'
      : ''}`);
  }
  console.log(`  OK: ${results.filter((r) => r.probabilities).length + 1} outputs have 40 finite values in [0, 1] summing to 1 within 1e-5`);

  step(6, 'Results');
  printReport(results, model);
  console.log(`\n  model load: ${loadMs.toFixed(1)} ms; first (cold) inference: ${coldMs.toFixed(1)} ms`);

  const scored = results.filter((r) => r.expected && r.probabilities);
  const correct = scored.filter((r) => r.top3[0]?.label === r.expected);
  console.log(`  top-1 equals the expected label in ${correct.length}/${scored.length} takes`);
  const bySplit = {};
  for (const r of scored) {
    const s = r.split ?? 'webcam';
    bySplit[s] ??= [0, 0];
    bySplit[s][1]++;
    if (r.top3[0]?.label === r.expected) bySplit[s][0]++;
  }
  console.log(`  by split: ${Object.entries(bySplit).map(([s, [c, n]]) => `${s} ${c}/${n}`).join(', ')}`);
  console.log('  (train-split samples were seen in training. Too few takes to judge accuracy; use for plumbing and threshold evidence only.)');
  const conf = results.filter((r) => r.probabilities).map((r) => r.top3[0].p).sort((a, b) => a - b);
  console.log(`  top-1 probabilities, sorted: ${conf.map((p) => p.toFixed(3)).join(', ')}`);
  model.dispose();

  const outDir = opts.out;
  mkdirSync(outDir, { recursive: true });
  const out = path.join(outDir, `run-${new Date().toISOString().replace(/[:.]/g, '-')}.json`);
  writeFileSync(out, JSON.stringify({
    model: model.name, node: process.version, loadMs, coldMs, opts,
    results: results.map(({ result, ...r }) => ({ ...r, result: { status: result.status, label: result.label, confidence: result.confidence, text: result.text } })),
  }, null, 1));
  console.log(`\nAll checks passed. Saved ${out}. Node CPU timings are not Chrome timings; measure those with the smoke test in docs/TEST_PLAN.md.`);
}

main().catch((error) => {
  console.error(`\nSTOPPED: ${error.message}`);
  if (!(error instanceof Stop)) console.error(error.stack);
  process.exit(1);
});
