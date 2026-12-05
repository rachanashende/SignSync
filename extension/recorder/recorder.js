import { hasHands, captionFor } from '../lib/segment_caption.js';
import { FilesetResolver, HolisticLandmarker } from '../vendor/mediapipe/vision_bundle.mjs';
import { preprocess } from '../lib/preprocess.js';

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
    const r = landmarker.detectForVideo(video, lastStamp);
    return { ok: true, left: r.leftHandLandmarks[0], right: r.rightHandLandmarks[0], pose: r.poseLandmarks[0] };
  } catch (error) {
    console.error(error);
    return { ok: false };
  }
}

function toRaw(frames) {
  const xyz = (points) => (points ? points.map((p) => [p.x, p.y, p.z]) : null);
  return {
    timestamps_ms: frames.map((f) => f.t),
    inference_ok: frames.map((f) => f.ok),
    left_hand_present: frames.map((f) => Boolean(f.left)),
    right_hand_present: frames.map((f) => Boolean(f.right)),
    pose_present: frames.map((f) => Boolean(f.pose)),
    left_hand_landmarks: frames.map((f) => xyz(f.left)),
    right_hand_landmarks: frames.map((f) => xyz(f.right)),
    pose_landmarks: frames.map((f) => xyz(f.pose)),
  };
}

function finishTake(label, frames) {
  const withHands = frames.filter((f) => f.left || f.right).length;
  if (frames.length === 0 || (label !== 'none' && withHands < frames.length / 3)) {
    setBusy(false, `Rejected: hands seen in only ${withHands}/${frames.length} frames. Try again.`);
    return;
  }
  const { final } = preprocess(toRaw(frames));
  samples.push({ label, features: Array.from(final) });
  sendCaption(final, frames.length);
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
      const { label, frames } = take;
      take = null;
      finishTake(label, frames);
    }
  }
  video.requestVideoFrameCallback(onFrame);
}

$('start').addEventListener('click', () => {
  if (busy) return;
  const label = $('label').value;
  setBusy(true, 'Get ready...');
  take = { label, frames: [], startedAt: Math.round(performance.now()) + COUNTDOWN_MS };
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
  setBusy(false, 'Ready.');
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

async function loadModel() {
  try {
    const labels = await (await fetch(chrome.runtime.getURL('restricted_model/labels.json'))).json();
    const model = await tf.loadGraphModel(chrome.runtime.getURL('restricted_model/model.json'));
    return { model, labels };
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

async function sendCaption(features, count) {
  modelPromise ??= loadModel();
  const loaded = await modelPromise;
  if (!loaded) return sendTestCaption(features, count);
  let text = 'No hands detected';
  if (hasHands(features)) {
    try {
      const result = captionFor(await predict(loaded.model, features), loaded.labels);
      if (result.status === 'caption') text = `${result.label} (${Math.round(result.confidence * 100)}%)`;
      else text = result.status === 'unsure' ? 'Unsure - please sign again' : 'Model error';
    } catch (error) {
      console.error(error);
      text = 'Model error';
    }
  }
  $('status').textContent += ` | Caption: ${text}`;
  chrome.storage.local.set({ caption: { text, at: Date.now() } });
}
