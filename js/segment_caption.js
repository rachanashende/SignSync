// One recording -> one result. Softmax is uncalibrated; the threshold is provisional.
const SLOTS = 60;
const FEATURES = 149;

export function hasHands(features) {
  for (let k = 0; k < SLOTS; k++) {
    if (features[k * FEATURES + 144] === 1 || features[k * FEATURES + 145] === 1) return true;
  }
  return false;
}

export function captionFor(probabilities, labels, threshold = 0.7) {
  const names = labels.index_to_class;
  const probs = Array.from(probabilities ?? []);
  const sum = probs.reduce((a, b) => a + b, 0);
  const valid = probs.length === names.length
    && probs.every((p) => Number.isFinite(p) && p >= 0 && p <= 1)
    && Math.abs(sum - 1) <= 1e-5;
  if (!valid) return { status: 'error', label: null, confidence: 0 };

  const confidence = Math.max(...probs);
  if (confidence < threshold) return { status: 'unsure', label: null, confidence };
  return { status: 'caption', label: names[probs.indexOf(confidence)], confidence };
}
