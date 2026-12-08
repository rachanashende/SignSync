
const toggleButton = document.getElementById("toggleButton");
const cameraButton = document.getElementById("cameraButton");
const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const helpText = document.getElementById("helpText");

async function updatePopup() {
  try {
    const result = await chrome.storage.local.get("enabled");
    const enabled = result.enabled === true;

    toggleButton.disabled = false;
    toggleButton.textContent = enabled
      ? "Disable Captions"
      : "Enable Captions";

    statusText.textContent = enabled
      ? "Captions are enabled"
      : "Captions are disabled";

    statusDot.classList.toggle("active", enabled);

    helpText.textContent = enabled
      ? "ASL caption overlay is enabled on Google Meet."
      : "Enable captions to show the overlay on Google Meet.";
  } catch (error) {
    console.error("Unable to read caption status:", error);
    statusText.textContent = "Unable to check status";
    toggleButton.disabled = true;
  }
}

toggleButton.addEventListener("click", async () => {
  try {
    const result = await chrome.storage.local.get("enabled");
    const enabled = result.enabled !== true;

    await chrome.storage.local.set({ enabled });
    await updatePopup();
  } catch (error) {
    console.error("Unable to update caption status:", error);
    helpText.textContent = "Unable to change caption status.";
  }
});

cameraButton.addEventListener("click", async () => {
  try {
    await chrome.tabs.create({
      url: chrome.runtime.getURL("camera/camera.html")
    });
  } catch (error) {
    console.error("Unable to open camera:", error);
    helpText.textContent = "Unable to open camera page.";
  }
});

updatePopup();
