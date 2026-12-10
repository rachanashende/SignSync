// One recording -> one result. Softmax is uncalibrated.

// The single caption threshold, used by the recorder and the offline tools.
// 0.60 is a DEMO setting tuned on one signer and 41 takes (docs/TEST_RESULTS.md, "Threshold sweep");
// the earlier provisional value was 0.70. Not a validated operating point.
export const CAPTION_THRESHOLD = 0.6;
const SLOTS = 60;
const FEATURES = 149;

export function hasHands(features) {
  for (let k = 0; k < SLOTS; k++) {
    if (features[k * FEATURES + 144] === 1 || features[k * FEATURES + 145] === 1) return true;
  }
  return false;
}

// Share of real (non-padding) slots in which either hand was found.
export function handShare(features) {
  let real = 0;
  let withHand = 0;
  for (let k = 0; k < SLOTS; k++) {
    if (features[k * FEATURES + 148] !== 1) continue;
    real++;
    if (features[k * FEATURES + 144] === 1 || features[k * FEATURES + 145] === 1) withHand++;
  }
  return real === 0 ? 0 : withHand / real;
}

export function captionFor(probabilities, labels, threshold = CAPTION_THRESHOLD) {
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

export function captionText(result) {
  if (result.status === 'caption') return `${result.label} (${Math.round(result.confidence * 100)}%)`;
  if (result.status === 'no-hands') return 'No hands detected';
  if (result.status === 'unsure') return 'Unsure - please sign again';
  return 'Model error';
}

// The whole per-take decision, shared by the recorder and tools/replay_takes.js.
// predict(features) must resolve to the model's 40 probabilities.
export async function captionForTake(features, predict, labels, threshold = CAPTION_THRESHOLD) {
  let result;
  if (!hasHands(features)) {
    result = { status: 'no-hands', label: null, confidence: 0 };
  } else {
    try {
      result = captionFor(await predict(features), labels, threshold);
    } catch (error) {
      result = { status: 'error', label: null, confidence: 0, error };
    }
  }
  return { ...result, text: captionText(result) };
}
