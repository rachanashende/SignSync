import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';

import { preprocess } from '../extension/lib/preprocess.js';
import { captionForTake, handShare } from '../extension/lib/segment_caption.js';
import { mockModel } from '../tools/replay/models.js';
import { readNpy } from '../tools/replay/npy.js';
import { replayTake } from '../tools/replay_takes.js';

const LABELS_URL = new URL('../handoff/isolated_word_v1/final_20261204_55a1/labels.json', import.meta.url);
const labels = existsSync(LABELS_URL) ? JSON.parse(readFileSync(LABELS_URL, 'utf8')) : null;
// Tests that need the frozen labels skip on a fresh clone instead of failing.
const needsLabels = labels ? {} : {
  skip: "needs the model owner's private handoff/isolated_word_v1/final_20261204_55a1/labels.json; not in a fresh clone",
};

// SYNTHETIC raw take in the recorder's toRaw() format: fake landmark values, not a real sign.
function syntheticRaw(frames, { hands = true } = {}) {
  const point = (i, t) => [0.4 + 0.001 * i + 0.0001 * t, 0.5 + 0.001 * i, 0.01 * i];
  const block = (n, t) => Array.from({ length: n }, (_, i) => point(i, t));
  const shoulders = (t) => {
    const pose = block(33, t);
    pose[11] = [0.6, 0.6, 0];
    pose[12] = [0.4, 0.6, 0];
    return pose;
  };
  const ts = Array.from({ length: frames }, (_, t) => Math.round(t * 75)); // about 13 FPS
  return {
    timestamps_ms: ts,
    inference_ok: ts.map(() => true),
    left_hand_present: ts.map(() => false),
    right_hand_present: ts.map(() => hands),
    pose_present: ts.map(() => true),
    left_hand_landmarks: ts.map(() => null),
    right_hand_landmarks: ts.map((_, t) => (hands ? block(21, t) : null)),
    pose_landmarks: ts.map((_, t) => shoulders(t)),
  };
}

test('raw take runs every stage and matches the extension preprocess', needsLabels, async () => {
  const raw = syntheticRaw(40);
  const model = mockModel(labels);
  const r = await replayTake({ name: 'synthetic', kind: 'raw', raw, expected: null }, model, { runs: 2 });
  for (const stage of ['pack', 'sample', 'normalize', 'preprocess_total', 'model', 'caption', 'end_to_end']) {
    assert.equal(r.timings[stage].length, 2, stage);
  }
  assert.equal(r.realSlots, 40);
  assert.equal(r.handShare, 1);
  const expected = await captionForTake(preprocess(raw).final, model.predict, labels);
  assert.equal(r.result.text, expected.text);
  assert.equal(r.result.status, 'caption'); // mock peak 0.8 >= CAPTION_THRESHOLD (0.6)
});

test('long raw take is sampled down to 60 slots', needsLabels, async () => {
  const r = await replayTake({ name: 'long', kind: 'raw', raw: syntheticRaw(150) }, mockModel(labels), { runs: 1 });
  assert.equal(r.realSlots, 60);
});

test('take without hands never reaches the model', needsLabels, async () => {
  let calls = 0;
  const model = { ...mockModel(labels), predict: async () => { calls++; return []; } };
  // A raw take without hands is rejected by the recorder gate before any model call.
  const r = await replayTake({ name: 'empty', kind: 'raw', raw: syntheticRaw(40, { hands: false }) }, model, { runs: 1 });
  assert.equal(r.result.status, 'rejected');
  assert.equal(r.handShare, 0);
  assert.equal(calls, 0);
  // Final features without hands (e.g. a 'none' take) give "No hands detected", also without a model call.
  const c = await captionForTake(preprocess(syntheticRaw(40, { hands: false })).final, model.predict, labels);
  assert.equal(c.text, 'No hands detected');
  assert.equal(calls, 0);
});

test('model failure becomes "Model error"', needsLabels, async () => {
  const features = preprocess(syntheticRaw(40)).final;
  const r = await captionForTake(features, async () => { throw new Error('boom'); }, labels);
  assert.equal(r.status, 'error');
  assert.equal(r.text, 'Model error');
});

test('low mock confidence is unsure', needsLabels, async () => {
  const features = preprocess(syntheticRaw(40)).final;
  const r = await captionForTake(features, mockModel(labels, { peak: 0.5 }).predict, labels);
  assert.equal(r.text, 'Unsure - please sign again');
});

test('handShare counts real slots only', () => {
  const f = new Float32Array(60 * 149);
  for (let k = 0; k < 4; k++) f[k * 149 + 148] = 1;
  f[0 * 149 + 144] = 1;
  f[2 * 149 + 145] = 1;
  assert.equal(handShare(f), 0.5);
  assert.equal(handShare(new Float32Array(60 * 149)), 0);
});

test('readNpy reads a float32 (2,3) array', () => {
  let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }";
  header = header.padEnd(64 - 10 - 1) + '\n';
  const head = Buffer.concat([Buffer.from([0x93]), Buffer.from('NUMPY'), Buffer.from([1, 0]),
    Buffer.from([header.length, 0]), Buffer.from(header, 'latin1')]);
  const body = Buffer.from(new Float32Array([1, 2, 3, 4.5, -5, 0]).buffer);
  const { shape, data } = readNpy(Buffer.concat([head, body]));
  assert.deepEqual(shape, [2, 3]);
  assert.deepEqual(Array.from(data), [1, 2, 3, 4.5, -5, 0]);
});

// ---- raw take export (recorder) -> harness ----
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { rawTakeRecord, takeGate, toRaw } from '../extension/lib/raw_take.js';
import { loadTakes } from '../tools/replay_takes.js';

// SYNTHETIC MediaPipe-shaped frames: {t, ok, left, right, pose} with {x, y, z} points.
function mediapipeFrames(count, { handsEvery = 1 } = {}) {
  const pts = (n, t) => Array.from({ length: n }, (_, i) => ({ x: 0.4 + 0.001 * i + 0.0001 * t, y: 0.5 + 0.001 * i, z: 0.01 * i }));
  return Array.from({ length: count }, (_, t) => {
    const pose = pts(33, t);
    pose[11] = { x: 0.6, y: 0.6, z: 0 };
    pose[12] = { x: 0.4, y: 0.6, z: 0 };
    return { t: t * 75, ok: true, left: undefined, right: t % handsEvery === 0 ? pts(21, t) : undefined, pose };
  });
}

test('minimal raw export keeps only pose points 11-16 and gives the same features', () => {
  const frames = mediapipeFrames(40);
  const full = toRaw(frames);
  const minimal = toRaw(frames, { minimal: true });
  const pose = minimal.pose_landmarks[0];
  assert.equal(pose.length, 33);
  pose.forEach((p, i) => assert.equal(p === null, !(i >= 11 && i <= 16), `point ${i}`));
  assert.deepEqual(preprocess(minimal).final, preprocess(full).final);
});

test('take gate matches the recorder rule (hands in at least 1/3 of frames)', () => {
  assert.equal(takeGate(toRaw(mediapipeFrames(30, { handsEvery: 3 })), 'hello').ok, true); // 10/30
  assert.equal(takeGate(toRaw(mediapipeFrames(30, { handsEvery: 4 })), 'hello').ok, false); // 8/30
  assert.equal(takeGate(toRaw(mediapipeFrames(30, { handsEvery: 4 })), 'none').ok, true);
  assert.equal(takeGate(toRaw([]), 'none').ok, false);
});

test('raw take files load into the harness, run pack and sample, and rejected takes stop at the gate', needsLabels, async () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'signsync-raw-'));
  try {
    for (const [name, every] of [['kept', 1], ['rejected', 4]]) {
      const raw = toRaw(mediapipeFrames(40, { handsEvery: every }), { minimal: true });
      writeFileSync(path.join(dir, `raw-${name}.json`), JSON.stringify(rawTakeRecord('hello', raw, takeGate(raw, 'hello'))));
    }
    const takes = loadTakes([dir]);
    assert.deepEqual(takes.map((t) => t.kind), ['raw', 'raw']);
    const [kept, rejected] = await Promise.all(takes.map((t) => replayTake(t, mockModel(labels), { runs: 1 })));
    for (const stage of ['pack', 'sample', 'normalize', 'model', 'end_to_end']) assert.ok(kept.timings[stage], stage);
    assert.equal(kept.realSlots, 40);
    assert.equal(rejected.result.status, 'rejected');
    assert.equal(rejected.timings.model, undefined);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
