// Raw landmarks -> final 60 x 149 model input (see FEATURE_CONTRACT.md).
const SLOTS = 60;
const FEATURES = 149;
const MAX_TIMESTAMP_MS = Math.floor(Number.MAX_SAFE_INTEGER / (SLOTS - 1));
const POSE_INDICES = [11, 12, 13, 14, 15, 16];
const HAND_INDICES = [...Array(21).keys()];
// name, first column, end column, flag column, point numbers
const GROUPS = [
  ['left_hand', 0, 63, 144, HAND_INDICES],
  ['right_hand', 63, 126, 145, HAND_INDICES],
  ['pose', 126, 144, 146, POSE_INDICES],
];
const MIN_SCALE = 0.001;

export function resampleSlots(times) {
  const n = times.length;
  if (n === 0) throw new Error('timestamps must not be empty');
  for (let i = 0; i < n; i++) {
    const t = times[i];
    if (!Number.isInteger(t) || t < 0 || t > MAX_TIMESTAMP_MS || (i > 0 && t <= times[i - 1])) {
      throw new Error('timestamps must be non-negative, increasing integer milliseconds');
    }
  }
  if (n < SLOTS) return Array.from({ length: SLOTS }, (_, k) => (k < n ? k : -1));

  const span = times[n - 1] - times[0];
  return Array.from({ length: SLOTS }, (_, k) => {
    // Subtract times[0] first so every number stays an exact integer
    const target = k * span;
    let best = 0;
    let bestDistance = Infinity;
    for (let i = 0; i < n; i++) {
      const distance = Math.abs((SLOTS - 1) * (times[i] - times[0]) - target);
      if (distance < bestDistance) { // strict "<" keeps the earlier frame on ties
        best = i;
        bestDistance = distance;
      }
    }
    return best;
  });
}

export function packFeatures(raw) {
  const count = raw.inference_ok.length;
  const out = new Float32Array(count * FEATURES);
  for (let t = 0; t < count; t++) {
    const row = out.subarray(t * FEATURES, (t + 1) * FEATURES);
    const ok = Boolean(raw.inference_ok[t]);
    for (const [name, start, , flag, points] of GROUPS) {
      if (!ok || !raw[`${name}_present`][t]) continue;
      points.forEach((point, i) => row.set(raw[`${name}_landmarks`][t][point], start + 3 * i));
      row[flag] = 1;
    }
    row[147] = ok ? 1 : 0;
    row[148] = 1;
  }
  if (!out.every(Number.isFinite)) throw new Error('features contain NaN or infinity');
  return out;
}

export function normalizeShoulders(features) {
  const out = features.slice();
  for (let offset = 0; offset < features.length; offset += FEATURES) {
    const row = features.subarray(offset, offset + FEATURES);
    if (row[148] === 0 || row[146] === 0) continue; // padding, or no pose
    const origin = [(row[126] + row[129]) / 2, (row[127] + row[130]) / 2];
    const dx = row[126] - row[129];
    const dy = row[127] - row[130];
    const scale = Math.sqrt(dx * dx + dy * dy);
    if (!Number.isFinite(scale) || scale <= MIN_SCALE) continue;

    const newRow = row.slice();
    for (const [, start, end, flag] of GROUPS) {
      if (row[flag] !== 1) continue;
      for (let col = start; col < end; col += 3) {
        newRow[col] = (row[col] - origin[0]) / scale; // X
        newRow[col + 1] = (row[col + 1] - origin[1]) / scale; // Y
      }
    }
    if (newRow.every(Number.isFinite)) out.set(newRow, offset);
  }
  return out;
}

export function preprocess(raw) {
  const packed = packFeatures(raw);
  const slots = resampleSlots(raw.timestamps_ms);
  const selected = new Float32Array(SLOTS * FEATURES); // padding stays zero
  slots.forEach((source, k) => {
    if (source >= 0) {
      selected.set(packed.subarray(source * FEATURES, (source + 1) * FEATURES), k * FEATURES);
    }
  });
  return {
    pre_resampling: packed,
    source_slots: slots,
    pre_normalization: selected,
    final: normalizeShoulders(selected),
  };
}
