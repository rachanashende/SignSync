import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, rmSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { rawTakeRecord, takeGate, toRaw } from '../extension/lib/raw_take.js';
import { graphModel } from '../tools/replay/models.js';
import { writeFakeGraphModel } from './fake_graph_model.js';

const SCRIPT = fileURLToPath(new URL('../tools/run_part_b.js', import.meta.url));

// These tests build a synthetic model with the frozen labels.json and run it with the vendored TF.js.
// Neither is in a fresh clone, so they skip (with the reason) instead of failing.
const missing = [
  ['handoff/isolated_word_v1/final_20261204_55a1/labels.json', "the model owner's private handoff folder"],
  ['extension/vendor/tfjs/tf.min.js', 'the vendored TF.js 4.22.0 (README, Setup)'],
].filter(([p]) => !existsSync(new URL(`../${p}`, import.meta.url)));
const needsFiles = missing.length
  ? { skip: `needs ${missing.map(([p, what]) => `${p} (${what})`).join(' and ')}; not in a fresh clone` }
  : {};

function workspace({ softmax = true } = {}) {
  const root = mkdtempSync(path.join(tmpdir(), 'signsync-partb-'));
  const model = path.join(root, 'model');
  const takes = path.join(root, 'takes');
  mkdirSync(model);
  mkdirSync(takes);
  writeFakeGraphModel(model, { softmax });
  // two SYNTHETIC raw takes: one kept, one rejected by the gate
  for (const [name, every] of [['kept', 1], ['rejected', 5]]) {
    const frames = Array.from({ length: 40 }, (_, t) => {
      const p = (n) => Array.from({ length: n }, (_, i) => ({ x: 0.4 + 0.002 * i + 0.001 * t, y: 0.5 + 0.001 * i, z: 0 }));
      const pose = p(33);
      pose[11] = { x: 0.6, y: 0.6, z: 0 };
      pose[12] = { x: 0.4, y: 0.6, z: 0 };
      return { t: t * 75, ok: true, right: t % every === 0 ? p(21) : undefined, pose };
    });
    const raw = toRaw(frames, { minimal: true });
    writeFileSync(path.join(takes, `raw-${name}.json`), JSON.stringify(rawTakeRecord('hello', raw, takeGate(raw, 'hello'))));
  }
  return { root, model, takes };
}

const run = (ws, ...extra) => spawnSync(process.execPath,
  [SCRIPT, '--model-dir', ws.model, '--runs', '2', '--out', path.join(ws.root, 'out'), ...extra, ws.takes], { encoding: 'utf8' });

test('graph adapter loads a GraphModel and returns 40 softmax values', needsFiles, async () => {
  const ws = workspace();
  try {
    const m = await graphModel(ws.model);
    const p = await m.predict(new Float32Array(60 * 149).fill(0.1));
    assert.equal(p.length, 40);
    assert.ok(Math.abs(p.reduce((a, b) => a + b, 0) - 1) < 1e-5);
    m.dispose();
  } finally { rmSync(ws.root, { recursive: true, force: true }); }
});

test('run_part_b passes on a complete synthetic model', needsFiles, () => {
  const ws = workspace();
  try {
    const r = run(ws);
    assert.equal(r.status, 0, r.stdout + r.stderr);
    assert.match(r.stdout, /OK: .*matches/);
    assert.match(r.stdout, /OK: 2 outputs have 40 finite values/);
    assert.match(r.stdout, /\| model \| 1 \|/);
    assert.match(r.stdout, /Rejected: hands in/);
    assert.match(r.stdout, /All checks passed/);
  } finally { rmSync(ws.root, { recursive: true, force: true }); }
});

test('run_part_b stops on logits output', needsFiles, () => {
  const ws = workspace({ softmax: false });
  try {
    const r = run(ws);
    assert.equal(r.status, 1);
    assert.match(r.stderr, /looks like logits/);
  } finally { rmSync(ws.root, { recursive: true, force: true }); }
});

test('run_part_b stops on a missing shard', needsFiles, () => {
  const ws = workspace();
  try {
    unlinkSync(path.join(ws.model, 'group1-shard2of3.bin'));
    const r = run(ws);
    assert.equal(r.status, 1);
    assert.match(r.stderr, /missing: group1-shard2of3\.bin/);
  } finally { rmSync(ws.root, { recursive: true, force: true }); }
});

test('run_part_b stops on a changed labels.json', needsFiles, () => {
  const ws = workspace();
  try {
    writeFileSync(path.join(ws.model, 'labels.json'), '{"index_to_class": []}');
    const r = run(ws);
    assert.equal(r.status, 1);
    assert.match(r.stderr, /labels\.json sha256 .* does not match/);
  } finally { rmSync(ws.root, { recursive: true, force: true }); }
});
