const MAX_FRAMES = 300;
const MAX_MS = 15000;
const video = document.getElementById('video');
const startButton = document.getElementById('start');
const stopButton = document.getElementById('stop');
const statusText = document.getElementById('status');

let recording = false;
let times = [];
let startedAt = 0;

function finish(message) {
  recording = false;
  startButton.disabled = false;
  stopButton.disabled = true;
  statusText.textContent = message;
}

function onFrame() {
  if (recording) {
    let t = Math.round(performance.now() - startedAt);
    if (times.length && t <= times[times.length - 1]) t = times[times.length - 1] + 1;
    if (times.length >= MAX_FRAMES || t > MAX_MS) {
      times = [];
      finish('Too long: recording discarded.');
    } else {
      times.push(t);
      statusText.textContent = `Recording: ${times.length} frames`;
    }
  }
  video.requestVideoFrameCallback(onFrame);
}

startButton.addEventListener('click', () => {
  times = [];
  startedAt = performance.now();
  recording = true;
  startButton.disabled = true;
  stopButton.disabled = false;
});

stopButton.addEventListener('click', () => {
  if (!recording) return;
  const seconds = times.length ? times[times.length - 1] / 1000 : 0;
  finish(`Stopped: ${times.length} frames in ${seconds.toFixed(1)} s`);
});

async function init() {
  video.srcObject = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
  await video.play();
  finish('Ready.');
  video.requestVideoFrameCallback(onFrame);
}

init().catch((error) => finish(`Camera error: ${error.message}`));
