import { hasHands, handShare, captionForTake } from '../lib/segment_caption.js';
import { FilesetResolver, HolisticLandmarker } from '../vendor/mediapipe/vision_bundle.mjs';
import { preprocess } from '../lib/preprocess.js';
import { rawTakeRecord, takeGate, toRaw } from '../lib/raw_take.js';

const COUNTDOWN_MS = 2000;
const RECORD_MS = 3000;
const $ = (id) => document.getElementById(id);
const video = $('video');

let landmarker;
let lastStamp = 0;
let take = null;
let busy = true;
const samples = [];

function setBusy(value, message) {
  busy = value;
  $('start').disabled = value;
  $('undo').disabled = value || samples.length === 0;
  $('save').disabled = value || samples.length === 0;
  $('status').textContent = message;
}

function countFor(label) {
  return samples.filter((s) => s.label === label).length;
}

function detect() {
  lastStamp = Math.max(Math.round(performance.now()), lastStamp + 1);
  try {
    const t0 = performance.now();
    const r = landmarker.detectForVideo(video, lastStamp);
    if (take) take.mediapipeMs.push(performance.now() - t0);
    return { ok: true, left: r.leftHandLandmarks[0], right: r.rightHandLandmarks[0], pose: r.poseLandmarks[0] };
  } catch (error) {
    console.error(error);
    return { ok: false };
  }
}

// ---- Opt-in raw take export (off by default) ----
// Writes one JSON file per take into data/raw_takes/ on this computer through the
// File System Access API. Nothing is uploaded; the folder handle lives only in this page.
let rawFolder = null;

async function chooseRawFolder() {
  try {
    const picked = await window.showDirectoryPicker({ id: 'signsync-data', mode: 'readwrite' });
    if (picked.name !== 'data') throw new Error('please choose the "data" folder inside the SignSync repository');
    rawFolder = await picked.getDirectoryHandle('raw_takes', { create: true });
    $('rawStatus').textContent = 'Saving raw takes to data/raw_takes/';
  } catch (error) {
    rawFolder = null;
    $('rawExport').checked = false;
    $('rawStatus').textContent = `Raw export off: ${error.message}`;
  }
}

$('rawExport').addEventListener('change', () => {
  if ($('rawExport').checked) {
    chooseRawFolder();
  } else {
    rawFolder = null;
    $('rawStatus').textContent = '';
  }
});

async function saveRawTake(label, frames, gate) {
  if (!rawFolder) return;
  try {
    const record = rawTakeRecord(label, toRaw(frames, { minimal: true }), gate);
    const file = await rawFolder.getFileHandle(`raw-${label}-${Date.now()}.json`, { create: true });
    const writer = await file.createWritable();
    await writer.write(JSON.stringify(record));
    await writer.close();
  } catch (error) {
    console.error(error);
    $('rawStatus').textContent = `Raw export failed: ${error.message}`;
  }
}

// Per-take timing, logged to the console as one "[SignSync timing]" JSON line (docs/TEST_PLAN.md, P1-P5).
const median = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length ? s[Math.floor((s.length - 1) / 2)] : null;
};
const round = (x) => (x == null ? null : Math.round(x * 100) / 100);

// ---- Threshold-test rows (docs/TEST_PLAN.md, threshold protocol) ----
// One row per take, kept in this page and saved as a CSV to Downloads. No network.
const thresholdRows = [];
const CSV_COLUMNS = ['take_type', 'true_label', 'top1_label', 'confidence', 'hand_frame_share', 'status'];

function addThresholdRow(row) {
  thresholdRows.push(row);
  console.log('[SignSync take]', JSON.stringify(row));
  $('saveCsv').disabled = false;
  $('csvCount').textContent = `${thresholdRows.length} rows`;
}

$('saveCsv').addEventListener('click', () => {
  const lines = [CSV_COLUMNS.join(','), ...thresholdRows.map((r) => CSV_COLUMNS.map((c) => r[c] ?? '').join(','))];
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([lines.join('\n') + '\n'], { type: 'text/csv' }));
  link.download = `signsync-threshold-${Date.now()}.csv`;
  link.click();
});

function finishTake(label, frames, mediapipeMs = []) {
  const takeType = $('takeType').value;
  const timing = {
    label, frames: frames.length, fps: round(frames.length / (RECORD_MS / 1000)),
    mediapipe_median_ms: round(median(mediapipeMs)), takeEnd: performance.now(),
  };
  const raw = toRaw(frames);
  const gate = takeGate(raw, label);
  saveRawTake(label, frames, gate); // also keeps rejected takes, for the no-hands test cases
  const { withHands } = gate;
  if (!gate.ok) {
    setBusy(false, `Rejected: hands seen in only ${withHands}/${frames.length} frames. Try again.`);
    console.log('[SignSync timing]', JSON.stringify({ ...timing, takeEnd: undefined, status: 'rejected' }));
    addThresholdRow({
      take_type: takeType, true_label: label, top1_label: '', confidence: '',
      hand_frame_share: frames.length ? (withHands / frames.length).toFixed(4) : '0', status: 'rejected',
    });
    return;
  }
  const p0 = performance.now();
  const { final } = preprocess(raw);
  timing.preprocess_ms = round(performance.now() - p0);
  samples.push({ label, features: Array.from(final) });
  sendCaption(final, frames.length, timing, { take_type: takeType, true_label: label });
  setBusy(false, `Kept "${label}" #${countFor(label)} (${frames.length} frames, hands in ${withHands}). Total ${samples.length}.`);
}

function onFrame() {
  const found = detect();
  if (take) {
    const t = lastStamp - take.startedAt;
    if (t < 0) {
      $('status').textContent = `Get ready... ${Math.ceil(-t / 1000)}`;
    } else if (t <= RECORD_MS) {
      take.frames.push({ t, ...found });
      $('status').textContent = 'SIGN NOW';
    } else {
      const { label, frames, mediapipeMs } = take;
      take = null;
      finishTake(label, frames, mediapipeMs);
    }
  }
  video.requestVideoFrameCallback(onFrame);
}

$('start').addEventListener('click', () => {
  if (busy) return;
  const label = $('label').value;
  setBusy(true, 'Get ready...');
  take = { label, frames: [], mediapipeMs: [], startedAt: Math.round(performance.now()) + COUNTDOWN_MS };
});

$('undo').addEventListener('click', () => {
  const removed = samples.pop();
  setBusy(false, `Removed last "${removed.label}" take. Total ${samples.length}.`);
});

$('save').addEventListener('click', () => {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([JSON.stringify(samples)], { type: 'application/json' }));
  link.download = `signsync-samples-${Date.now()}.json`;
  link.click();
  $('status').textContent = `Saved ${samples.length} takes to Downloads.`;
});

window.addEventListener('beforeunload', (event) => {
  if (samples.length) event.preventDefault();
});

async function init() {
  setBusy(true, 'Loading MediaPipe...');
  const fileset = await FilesetResolver.forVisionTasks(chrome.runtime.getURL('vendor/mediapipe/wasm'));
  landmarker = await HolisticLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: chrome.runtime.getURL('models/holistic_landmarker.task') },
    runningMode: 'VIDEO',
  });
  video.srcObject = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
  await video.play();
  // Load the model now (same loadModel() as before), so a failure shows before any take.
  setBusy(true, 'Loading model...');
  modelPromise ??= loadModel();
  const loaded = await modelPromise;
  $('modelWarning').hidden = Boolean(loaded);
  setBusy(false, loaded ? 'Ready.' : 'Model not loaded - see console');
  video.requestVideoFrameCallback(onFrame);
}

init().catch((error) => setBusy(true, `Error: ${error.message}`));

function sendTestCaption(features, count) {
  const text = hasHands(features)
    ? `[TEST - no model] Recording received: ${count} frames`
    : 'No hands detected';
  chrome.storage.local.set({ caption: { text, at: Date.now() } });
}

let modelPromise;

// Backend for testing: recorder.html?backend=cpu or ?backend=webgl (default: TF.js picks, normally webgl).
const requestedBackend = new URLSearchParams(location.search).get('backend');

const backendName = () => (typeof tf.getBackend === 'function' ? tf.getBackend() : 'unknown');

async function loadModel() {
  try {
    if (requestedBackend) {
      if (typeof tf.setBackend !== 'function') {
        console.log('[SignSync] backend selection not available, using default');
      } else if (!(await tf.setBackend(requestedBackend))) {
        throw new Error(`TF.js backend "${requestedBackend}" is not available`);
      }
    }
    await tf.ready();
    const t0 = performance.now();
    const labels = await (await fetch(chrome.runtime.getURL('restricted_model/labels.json'))).json();
    const model = await tf.loadGraphModel(chrome.runtime.getURL('restricted_model/model.json'));
    const loadMs = round(performance.now() - t0);
    console.log(`[SignSync] model loaded on TF.js backend ${backendName()} in ${loadMs} ms`);
    return { model, labels, loadMs, first: true };
  } catch (error) {
    console.log('Model not available:', error.message);
    return null;
  }
}

async function predict(model, features) {
  const x = tf.tensor(features, [1, 60, 149], 'float32');
  let y;
  try {
    y = await model.executeAsync({ landmarks: x }, 'Identity:0');
    return Array.from(await y.data());
  } finally {
    x.dispose();
    if (y) y.dispose();
  }
}

async function sendCaption(features, count, timing = {}, takeInfo = null) {
  modelPromise ??= loadModel();
  const loaded = await modelPromise;
  const share = handShare(features).toFixed(4);
  if (!loaded) {
    if (takeInfo) addThresholdRow({ ...takeInfo, top1_label: '', confidence: '', hand_frame_share: share, status: 'no-model' });
    return sendTestCaption(features, count);
  }
  let modelMs = null;
  let probs = null;
  const timedPredict = async (f) => {
    const m0 = performance.now();
    try {
      probs = await predict(loaded.model, f);
      return probs;
    } finally {
      modelMs = performance.now() - m0;
    }
  };
  const result = await captionForTake(features, timedPredict, loaded.labels);
  if (result.error) console.error(result.error);
  const { text } = result;
  if (takeInfo) {
    // Top-1 from the raw softmax, so takes shown as "Unsure" still record what the model guessed.
    const top = probs && probs.length ? probs.indexOf(Math.max(...probs)) : -1;
    addThresholdRow({
      ...takeInfo,
      top1_label: top >= 0 ? loaded.labels.index_to_class[top] : '',
      confidence: top >= 0 ? probs[top].toFixed(4) : '',
      hand_frame_share: share, status: result.status,
    });
  }
  $('status').textContent += ` | Caption: ${text}`;
  await chrome.storage.local.set({ caption: { text, at: Date.now() } });
  const { takeEnd, ...rest } = timing;
  console.log('[SignSync timing]', JSON.stringify({
    ...rest, backend: backendName(), status: result.status, caption: text,
    top1: result.label ?? null, confidence: round(result.confidence),
    model_ms: round(modelMs), first_inference: loaded.first, model_load_ms: loaded.first ? loaded.loadMs : undefined,
    take_end_to_caption_stored_ms: takeEnd ? round(performance.now() - takeEnd) : null,
    num_tensors: typeof tf.memory === 'function' ? tf.memory().numTensors : null,
  }));
  loaded.first = false;
}
