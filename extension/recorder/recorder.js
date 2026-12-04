import { FilesetResolver, HolisticLandmarker } from '../vendor/mediapipe/vision_bundle.mjs';

const MAX_FRAMES = 300;
const MAX_MS = 15000;
const video = document.getElementById('video');
const startButton = document.getElementById('start');
const stopButton = document.getElementById('stop');
const statusText = document.getElementById('status');

let landmarker;
let recording = false;
let frames = [];
let startedAt = 0;
let lastStamp = 0;

function finish(message) {
  recording = false;
  startButton.disabled = false;
  stopButton.disabled = true;
  statusText.textContent = message;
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

function onFrame() {
  const found = detect();
  const seen = `left:${found.left ? 'yes' : 'no'} right:${found.right ? 'yes' : 'no'} pose:${found.pose ? 'yes' : 'no'}`;
  if (recording) {
    const t = lastStamp - startedAt;
    if (frames.length >= MAX_FRAMES || t > MAX_MS) {
      frames = [];
      finish('Too long: recording discarded.');
    } else {
      frames.push({ t, ...found });
      statusText.textContent = `Recording: ${frames.length} frames | ${seen}`;
    }
  } else if (!startButton.disabled) {
    document.title = seen;
  }
  video.requestVideoFrameCallback(onFrame);
}

startButton.addEventListener('click', () => {
  frames = [];
  startedAt = lastStamp;
  recording = true;
  startButton.disabled = true;
  stopButton.disabled = false;
});

stopButton.addEventListener('click', () => {
  if (!recording) return;
  const seconds = frames.length ? frames[frames.length - 1].t / 1000 : 0;
  const count = (key) => frames.filter((f) => f[key]).length;
  finish(`Stopped: ${frames.length} frames in ${seconds.toFixed(1)} s | left ${count('left')}, right ${count('right')}, pose ${count('pose')}`);
});

async function init() {
  statusText.textContent = 'Loading MediaPipe...';
  const fileset = await FilesetResolver.forVisionTasks(chrome.runtime.getURL('vendor/mediapipe/wasm'));
  landmarker = await HolisticLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: chrome.runtime.getURL('models/holistic_landmarker.task') },
    runningMode: 'VIDEO',
  });
  video.srcObject = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
  await video.play();
  finish('Ready.');
  video.requestVideoFrameCallback(onFrame);
}

init().catch((error) => finish(`Error: ${error.message}`));
