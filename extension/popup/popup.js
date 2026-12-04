const cameraButton = document.getElementById("cameraButton");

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