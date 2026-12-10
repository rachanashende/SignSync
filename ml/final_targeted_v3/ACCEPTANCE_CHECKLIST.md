# Integration acceptance

- [ ] Verify exact public source SHA allowlist; all relative imports resolve.
- [ ] Preserve frozen149 model/labels/preprocessing in its original namespace.
- [ ] Obtain artifact-specific written/use clearance before moving any weights,
      learned scales/calibration or task bundle. Personal assets have separate consent scope.
- [ ] Verify every model.json reference, shard byte count/hash and exact labels.
- [ ] Test raw-coordinate, dimensions, masks, normalized-input and softmax parity
      against existing authorized fixtures. Never publish private fixtures.
- [ ] Verify mirrored preview does not mirror inputs or swap anatomical sides.
- [ ] Test no-hand/invalid input, tracking loss, return after loss, and reset while
      async inference is pending; no stale emissions; completed captions preserved.
- [ ] Verify unchanged thresholds, T/M mass blending, motion/circular gates,
      first-letter readiness, holds, OTHER release and repeated letters.
- [ ] Verify one bounded worker,15Hz sampling/native timestamps and correct60-slot
      padding/resampling; no fixed four-second window or forced expected tokens.
- [ ] Verify arbitrary five-letter strings, both partial and complete caption drafts,
      supported numeric/MORNING composition and clear/reset behavior.
- [ ] Test actual extension target CPU/WebGL/WASM, model disposal, permissions,
      UI/message wiring and measured end-to-end latency. Unit tests are not this test.
- [ ] Keep fresh labelled evaluation separate from training and reused validation.
      Record raw accuracy, acceptance coverage, conditional accuracy and rejects.
- [ ] Do not claim >=90%, reliable A-Z or continuous translation: final16-class
      accuracy is unmeasured; earlier continuous attempts failed.
