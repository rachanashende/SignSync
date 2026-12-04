
const toggleButton = document.getElementById("toggleButton");
const statusText = document.getElementById("statusText");
const statusDot = document.getElementById("statusDot");
const helpText = document.getElementById("helpText");

let enabled = false;
let meetTabAvailable = false;

async function initialize() {
  const tabs = await chrome.tabs.query({
    active: true,
    currentWindow: true
  });

  const tab = tabs[0];
  meetTabAvailable = Boolean(
    tab?.url && tab.url.startsWith("https://meet.google.com/")
  );

  const result = await chrome.storage.local.get("enabled");
  enabled = result.enabled === true;

  if (!meetTabAvailable) {
    statusText.textContent = "Google Meet not detected";
    statusDot.classList.remove("active");
    toggleButton.textContent = "Open Google Meet";
    toggleButton.disabled = true;
    helpText.textContent = "Open a Google Meet meeting, then reopen SignSync.";
    return;
  }

  updateInterface();
  toggleButton.disabled = false;
}

function updateInterface() {
  statusText.textContent = enabled ? "SignSync is enabled" : "SignSync is disabled";
  statusDot.classList.toggle("active", enabled);
  toggleButton.textContent = enabled ? "Disable SignSync" : "Enable SignSync";
  helpText.textContent = enabled
    ? "Caption overlay is ready. Model integration is the next step."
    : "Enable SignSync to display the caption overlay in Google Meet.";
}

toggleButton.addEventListener("click", async () => {
  if (!meetTabAvailable) return;

  enabled = !enabled;
  await chrome.storage.local.set({ enabled });
  updateInterface();
});

initialize().catch((error) => {
  console.error("SignSync popup error:", error);
  statusText.textContent = "Unable to load extension";
  helpText.textContent = "Please reload the extension and try again.";
});
