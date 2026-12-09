
const video = document.getElementById("cameraVideo");
const startButton = document.getElementById("startButton");
const stopButton = document.getElementById("stopButton");
const statusText = document.getElementById("status");

let cameraStream = null;

async function startCamera() {
  try {
    statusText.textContent = "Requesting camera permission...";

    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: "user"
      },
      audio: false
    });

    video.srcObject = cameraStream;
    await video.play();

    startButton.disabled = true;
    stopButton.disabled = false;

    statusText.textContent = "Camera is running successfully.";
  } catch (error) {
    console.error("Camera error:", error);

    statusText.textContent =
      error.name === "NotAllowedError"
        ? "Camera permission denied. Allow camera access and retry."
        : "Unable to access camera: " + error.message;
  }
}

function stopCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach(track => track.stop());
    cameraStream = null;
  }

  video.srcObject = null;
  startButton.disabled = false;
  stopButton.disabled = true;

  statusText.textContent = "Camera is currently stopped.";
}

startButton.addEventListener("click", startCamera);
stopButton.addEventListener("click", stopCamera);

window.addEventListener("beforeunload", stopCamera);
