
const OVERLAY_ID = "signsync-caption-overlay";

function showCaptionOverlay() {
  let overlay = document.getElementById(OVERLAY_ID);

  if (!overlay) {
    overlay = document.createElement("div");
    overlay.id = OVERLAY_ID;

    const title = document.createElement("div");
    title.className = "signsync-title";
    title.textContent = "SignSync";

    const caption = document.createElement("div");
    caption.className = "signsync-caption";
    caption.textContent = "Waiting for ASL recognition model...";

    overlay.append(title, caption);
    document.body.appendChild(overlay);
  }

  overlay.style.display = "block";
}

function hideCaptionOverlay() {
  const overlay = document.getElementById(OVERLAY_ID);

  if (overlay) {
    overlay.style.display = "none";
  }
}

async function updateOverlay() {
  const result = await chrome.storage.local.get("enabled");

  if (result.enabled === true) {
    showCaptionOverlay();
  } else {
    hideCaptionOverlay();
  }
}

updateOverlay();

chrome.storage.onChanged.addListener((changes, areaName) => {
  if (areaName === "local" && changes.enabled) {
    updateOverlay();
  }
});

chrome.storage.onChanged.addListener((changes, areaName) => {
  if (areaName === "local" && changes.caption) {
    const box = document.querySelector(`#${OVERLAY_ID} .signsync-caption`);
    if (box) box.textContent = changes.caption.newValue.text;
  }
});
