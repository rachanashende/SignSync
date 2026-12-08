
chrome.runtime.onInstalled.addListener(async () => {
  const result = await chrome.storage.local.get("enabled");

  if (typeof result.enabled !== "boolean") {
    await chrome.storage.local.set({ enabled: false });
  }

  console.log("SignSync extension installed.");
});
