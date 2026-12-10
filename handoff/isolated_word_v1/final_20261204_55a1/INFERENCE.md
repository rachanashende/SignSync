# GraphModel loading and inference

This guide describes the verified interface; it is not an implemented extension. First obtain model-redistribution clearance. Weights are intentionally absent from the public package and private webcam fixture package.

The restricted model consists of model.json and all three group1-shard*.bin files, with the exact labels.json alongside it. Keep relative shard paths intact. GraphModel files total ~9.98 MiB including labels; no quantization was used. Check the export hash manifest before use. Use TF.js 4.22.0, `tf.loadGraphModel`, not `loadLayersModel`. Model input is float32 landmarks `[batch,60,149]`; output alias probabilities is graph node `Identity:0`, `[batch,40]`. Labels are exactly `labels.json.index_to_class`, not alphabetical sorting at runtime or an old ten-class mapping.

Once sharing is cleared, place the restricted files only in an authorized local development location excluded from commits. Bundle TF.js with the extension build; do not use the export test's inline HTML as an MV3 page. The following illustrates loading from an extension-owned page/context after Member 3 verifies its CSP/backend setup. It is not a content-script or service-worker architecture prescription.

```javascript
// tf is the project's locally bundled TF.js 4.22.0 instance.
const modelURL = chrome.runtime.getURL('restricted_model/model.json');
const labelsURL = chrome.runtime.getURL('restricted_model/labels.json');
const labels = await (await fetch(labelsURL)).json();
if (labels.index_to_class.length !== 40 ||
    labels.index_to_class.some((name, i) => labels.class_to_index[name] !== i)) {
  throw new Error('Invalid label mapping');
}
// Acceptance tests must also check these bytes against the frozen labels hash.
const model = await tf.loadGraphModel(modelURL);
if (model.inputs.length !== 1 || model.inputs[0].dtype !== 'float32' ||
    JSON.stringify(model.inputs[0].shape) !== '[-1,60,149]') {
  throw new Error('Incompatible GraphModel input');
}

async function predictIsolated(finalFeatures) {
  // Input has ALREADY been packed/resampled/shoulder-normalized exactly once.
  if (!(finalFeatures instanceof Float32Array) || finalFeatures.length !== 60*149 ||
      !finalFeatures.every(Number.isFinite)) throw new Error('Invalid final features');
  const x = tf.tensor(finalFeatures, [1,60,149], 'float32');
  let y;
  try {
    y = await model.executeAsync({landmarks: x}, 'Identity:0');
    if (JSON.stringify(y.shape) !== '[1,40]') throw new Error('Invalid output shape');
    const probabilities = Array.from(await y.data());
    if (probabilities.some(v => !Number.isFinite(v) || v < 0 || v > 1) ||
        Math.abs(probabilities.reduce((a,b) => a+b,0)-1) > 1e-5) {
      throw new Error('Invalid probabilities');
    }
    const top3 = probabilities.map((p,i) => ({label: labels.index_to_class[i], p, index:i}))
      .sort((a,b) => b.p-a.p || a.index-b.index).slice(0,3);
    return {probabilities, top3}; // Uncalibrated candidates; not proof of a valid sign.
  } finally {x.dispose(); if (y) y.dispose();}
}
// model.dispose() when its owning inference context shuts down.
```

Maintain a separate readiness/recording state before calling this function; valid shape alone does not prove a complete sign. Never silently normalize finalFeatures again. Preserve model probabilities for parity tests; UI abstention does not alter model inputs or invent an idle output class.

Chrome requirements: bundle executable code locally and use runtime.getURL for packaged assets, following [MV3 security guidance](https://developer.chrome.com/docs/extensions/develop/migrate/improve-security) and the [runtime API](https://developer.chrome.com/docs/extensions/reference/api/runtime#method-getURL). Verify the chosen TF.js build under actual extension CSP rather than weakening policies to force it to work. Restrict permissions/resources to the chosen context; page-accessible resources are a separate decision. No extension was modified or tested here. Export parity used actual Edge CPU/WebGL, not an MV3 extension or Google Chrome.
