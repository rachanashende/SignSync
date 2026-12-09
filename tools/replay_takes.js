// Replay recorded takes through the extension's own per-take pipeline and time each stage:
//   raw take -> packFeatures -> resampleSlots (60 slots) -> normalizeShoulders -> model -> captionFor
// using extension/lib/preprocess.js and extension/lib/segment_caption.js unchanged.
//
//   node tools/replay_takes.js [options] [files or folders...]
//     --model mock            fake model (default): plumbing and timing only
//     --model graph:<dir>     real TF.js GraphModel (model.json, group1-shard*.bin, labels.json)
//     --labels <file>         labels for the mock (default: handoff labels.json)
//     --threshold <p>         caption threshold passed to captionFor (default CAPTION_THRESHOLD, as in the recorder)
//     --runs <n>              timed repetitions per stage (default 30, after 3 warm-up runs)
//     --json <file>           also write every result and timing as JSON
//
// Accepted inputs (default: data/integration_samples data/samples):
//   *.npy                         (60,149) float32 selected frames, before shoulder normalization
//   recorder JSON [{label, features}]   final 60*149 features, already normalized
//   raw take JSON {label, raw} or [{label, raw}], raw in the recorder's toRaw() format
//                                 (written by the recorder's opt-in raw export to data/raw_takes/)
// Stages a take cannot run (its data is already past them) are reported as skipped.
// Raw takes first go through the recorder's take gate; rejected takes stop there, as in the recorder.
import { existsSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';

import { normalizeShoulders, packFeatures, preprocess, resampleSlots } from '../extension/lib/preprocess.js';
import { takeGate } from '../extension/lib/raw_take.js';
import { CAPTION_THRESHOLD, captionFor, captionForTake, handShare } from '../extension/lib/segment_caption.js';
import { graphModel, loadLabels, mockModel } from './replay/models.js';
import { readNpy } from './replay/npy.js';

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const DEFAULT_PATHS = ['integration_samples', 'samples', 'raw_takes'].map((d) => path.join(ROOT, 'data', d));
const SLOTS = 60;
const FEATURES = 149;

// ---------- inputs ----------

function shouldersNormalized(features) {
  // True when every real pose frame already has shoulder midpoint 0 and width 1.
  let seen = 0;
  for (let k = 0; k < SLOTS; k++) {
    const r = k * FEATURES;
    if (features[r + 148] !== 1 || features[r + 146] !== 1) continue;
    seen++;
    const midX = (features[r + 126] + features[r + 129]) / 2;
    const midY = (features[r + 127] + features[r + 130]) / 2;
    const width = Math.hypot(features[r + 126] - features[r + 129], features[r + 127] - features[r + 130]);
    if (Math.abs(midX) > 1e-4 || Math.abs(midY) > 1e-4 || Math.abs(width - 1) > 1e-4) return false;
  }
  return seen > 0;
}

function manifestSplits(dir) {
  const file = path.join(dir, 'manifest.json');
  if (!existsSync(file)) return {};
  const splits = {};
  for (const s of JSON.parse(readFileSync(file, 'utf8')).samples ?? []) splits[s.array_file] = s.split;
  return splits;
}

function takesFromFile(file) {
  const name = path.basename(file);
  if (file.endsWith('.npy')) {
    const { shape, data } = readNpy(readFileSync(file));
    if (shape.join() !== `${SLOTS},${FEATURES}`) throw new Error(`${name}: shape ${shape}`);
    const gloss = /^PROVISIONAL_(.+)_\d+\.npy$/.exec(name)?.[1] ?? null;
    const split = manifestSplits(path.dirname(file))[name] ?? null;
    return [{ name, expected: gloss, split, kind: 'selected', features: data }];
  }
  if (!file.endsWith('.json') || name === 'manifest.json') return [];
  const parsed = JSON.parse(readFileSync(file, 'utf8'));
  const list = Array.isArray(parsed) ? parsed : [parsed];
  return list.map((t, i) => {
    const id = `${path.basename(file, '.json')}#${i}`;
    if (t.raw) return { name: id, expected: t.label ?? null, kind: 'raw', raw: t.raw };
    if (t.features?.length === SLOTS * FEATURES) {
      return { name: id, expected: t.label ?? null, kind: 'final', features: Float32Array.from(t.features) };
    }
    throw new Error(`${id}: neither raw nor 60*149 features`);
  });
}

export function loadTakes(paths) {
  const takes = [];
  for (const p of paths) {
    if (!existsSync(p)) continue;
    const files = statSync(p).isDirectory()
      ? readdirSync(p).sort().map((f) => path.join(p, f))
      : [p];
    for (const f of files) takes.push(...takesFromFile(f));
  }
  return takes;
}

// ---------- timing ----------

async function time(fn, runs) {
  for (let i = 0; i < 3; i++) await fn();
  const ms = [];
  let value;
  for (let i = 0; i < runs; i++) {
    const t0 = performance.now();
    value = await fn();
    ms.push(performance.now() - t0);
  }
  return { ms, value };
}

function stats(ms) {
  const s = [...ms].sort((a, b) => a - b);
  const at = (q) => s[Math.min(s.length - 1, Math.floor(q * s.length))];
  return { n: s.length, median: at(0.5), p95: at(0.95), max: s[s.length - 1] };
}

// ---------- replay ----------

export async function replayTake(take, model, { threshold = CAPTION_THRESHOLD, runs = 30 } = {}) {
  const timings = {};
  const skipped = {};
  let final;

  if (take.kind === 'raw') {
    const gate = takeGate(take.raw, take.expected);
    if (!gate.ok) {
      const result = { status: 'rejected', label: null, confidence: 0,
        text: `Rejected: hands in ${gate.withHands}/${gate.frames} frames` };
      return { name: take.name, kind: take.kind, expected: take.expected, split: take.split ?? null,
        realSlots: 0, handShare: gate.frames ? gate.withHands / gate.frames : 0,
        result, probabilities: null, top3: [], timings, skipped: { all: 'take rejected by the recorder gate' } };
    }
    timings.pack = (await time(() => packFeatures(take.raw), runs)).ms;
    timings.sample = (await time(() => resampleSlots(take.raw.timestamps_ms), runs)).ms;
    const pre = preprocess(take.raw);
    timings.normalize = (await time(() => normalizeShoulders(pre.pre_normalization), runs)).ms;
    timings.preprocess_total = (await time(() => preprocess(take.raw), runs)).ms;
    final = pre.final;
  } else {
    skipped.pack = skipped.sample = 'input is already 60 selected slots';
    if (take.kind === 'selected' && !shouldersNormalized(take.features)) {
      const r = await time(() => normalizeShoulders(take.features), runs);
      timings.normalize = r.ms;
      final = r.value;
    } else {
      skipped.normalize = 'input is already shoulder-normalized';
      final = take.features;
    }
  }

  const predicted = await time(() => model.predict(final), runs);
  timings.model = predicted.ms;
  const probabilities = predicted.value;
  timings.caption = (await time(() => captionFor(probabilities, model.labels, threshold), runs)).ms;

  // End to end from this take's input to the caption text, as the recorder runs it.
  const e2e = await time(async () => {
    if (take.kind === 'raw') takeGate(take.raw, take.expected);
    const features = take.kind === 'raw' ? preprocess(take.raw).final
      : timings.normalize ? normalizeShoulders(take.features) : take.features;
    return captionForTake(features, (f) => model.predict(f), model.labels, threshold);
  }, runs);
  timings.end_to_end = e2e.ms;

  const names = model.labels.index_to_class;
  const top3 = probabilities.map((p, i) => ({ label: names[i], p, i }))
    .sort((a, b) => b.p - a.p || a.i - b.i).slice(0, 3)
    .map(({ label, p }) => ({ label, p }));
  let real = 0;
  for (let k = 0; k < SLOTS; k++) if (final[k * FEATURES + 148] === 1) real++;
  return {
    name: take.name,
    kind: take.kind,
    expected: take.expected,
    split: take.split ?? null,
    realSlots: real,
    handShare: handShare(final),
    result: e2e.value,
    probabilities,
    top3,
    timings,
    skipped,
  };
}

// ---------- CLI ----------

function parseArgs(argv) {
  const opts = { model: 'mock', threshold: CAPTION_THRESHOLD, runs: 30, json: null, labels: null, paths: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--model') opts.model = argv[++i];
    else if (a === '--threshold') opts.threshold = Number(argv[++i]);
    else if (a === '--runs') opts.runs = Number(argv[++i]);
    else if (a === '--json') opts.json = argv[++i];
    else if (a === '--labels') opts.labels = argv[++i];
    else opts.paths.push(a);
  }
  if (!opts.paths.length) opts.paths = DEFAULT_PATHS;
  return opts;
}

export async function makeModel(opts) {
  if (opts.model.startsWith('graph:')) return graphModel(path.resolve(opts.model.slice(6)));
  if (opts.model !== 'mock') throw new Error(`unknown --model ${opts.model}`);
  const file = opts.labels ?? [
    path.join(ROOT, 'extension', 'restricted_model', 'labels.json'),
    path.join(ROOT, 'handoff', 'isolated_word_v1', 'final_20261204_55a1', 'labels.json'),
  ].find(existsSync);
  if (!file) throw new Error('no labels.json found; pass --labels');
  return mockModel(loadLabels(file).labels);
}

const pct = (x) => `${Math.round(x * 100)}%`;

export function printReport(results, model) {
  console.log('| take | input | expected | real slots | hand share | caption | top 3 |');
  console.log('|---|---|---|---|---|---|---|');
  for (const r of results) {
    const top = r.top3.map((t) => `${t.label} ${t.p.toFixed(2)}`).join(', ');
    console.log(`| ${r.name} | ${r.kind} | ${r.expected ?? '-'}${r.split ? ` (${r.split})` : ''} | ${r.realSlots} | ${pct(r.handShare)} | ${r.result.text} | ${top} |`);
  }

  const stages = ['pack', 'sample', 'normalize', 'preprocess_total', 'model', 'caption', 'end_to_end'];
  console.log('\n| stage | takes | median ms | p95 ms | max ms |');
  console.log('|---|---|---|---|---|');
  for (const stage of stages) {
    const ran = results.filter((r) => r.timings[stage]);
    if (!ran.length) {
      console.log(`| ${stage} | 0 | skipped | | |`);
      continue;
    }
    const s = stats(ran.flatMap((r) => r.timings[stage]));
    console.log(`| ${stage} | ${ran.length} | ${s.median.toFixed(3)} | ${s.p95.toFixed(3)} | ${s.max.toFixed(3)} |`);
  }
  const skippedNotes = new Set(results.flatMap((r) => Object.entries(r.skipped).map(([s, why]) => `${s}: ${why}`)));
  for (const note of skippedNotes) console.log(`- skipped for some takes: ${note}`);
  if (model.name.startsWith('mock')) {
    console.log('\nMock model: captions and model timings are FAKE and say nothing about recognition.');
  }
  console.log('Timings cover in-process computation only: no camera, MediaPipe, countdown, 3 s take or Meet overlay.');

}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const takes = loadTakes(opts.paths);
  if (!takes.length) {
    console.error(`No takes found in: ${opts.paths.join(', ')}`);
    process.exit(1);
  }
  const model = await makeModel(opts);
  console.log(`Model: ${model.name}`);
  console.log(`Threshold ${opts.threshold}, ${opts.runs} timed runs per stage, Node ${process.version}\n`);

  const results = [];
  for (const take of takes) results.push(await replayTake(take, model, opts));
  model.dispose();

  printReport(results, model);

  if (opts.json) {
    writeFileSync(opts.json, JSON.stringify({ model: model.name, opts, results }, null, 1));
    console.log(`Wrote ${opts.json}`);
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((error) => {
    console.error(error.message);
    process.exit(1);
  });
}
