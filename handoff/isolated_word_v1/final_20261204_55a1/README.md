# Member 3: final isolated-word baseline handoff

Version: `final_20261204_55a1`. This replaces the active instructions in the earlier partial handoff and private-fixture update. Those packages remain historical records. **EXPERIMENTAL: isolated words only.** The team may begin JS preprocessing work now. Model transfer stays blocked pending redistribution clearance.

Read in order: [FEATURE_CONTRACT.md](FEATURE_CONTRACT.md), [INFERENCE.md](INFERENCE.md), [JS_ACCEPTANCE_TESTS.md](JS_ACCEPTANCE_TESTS.md), [TRANSFER_RULES.md](TRANSFER_RULES.md). Current verification state is [VALIDATION_STATUS.json](VALIDATION_STATUS.json). [model_contract.json](model_contract.json), [feature_indices.csv](feature_indices.csv) and the byte-identical [labels.json](labels.json) define the interface. The labels file retains a historical status string; it does not override current validation results.

| Deliverable | State | Sharing |
|---|---|---|
| Exact reference code, specs, ordered 40 labels, acceptance checklist | Ready here | Public PR allowlist, subject to project code-sharing policy |
| Eight original webcam fixtures with raw/intermediate/final stages | Completed, previously verified; kept separately | Consented team only, no public PR/upload or onward sharing |
| SavedModel and TF.js GraphModel | Converted and parity-verified locally | Restricted; keep local pending model-redistribution clearance |
| Member 3 JS preprocessing, Chrome extension and webcam accuracy | Not validated by export parity | Acceptance work remains |

The model input is float32 `[batch,60,149]`, output `[batch,40]` uncalibrated softmax. This shape is version-specific to `ASL_CITIZEN_40_SHOULDER_XY_v1-PROVISIONAL`. No fixed four-second window, trained idle/no-sign class, automatic sign boundaries or continuous-sentence decoder exists. A future fingerspelling/continuous contract can differ.

Previously recorded model results: TRAIN 85.29%, VAL 55.84% accuracy; historical held-out aggregate 47.1660% accuracy / 0.45954 macro-F1. These recorded figures were reused without accessing TEST and do not measure webcam accuracy. Original fixture attempts include unresolved misclassifications; numerically identical wrong predictions are parity successes, not successful sign recognition. Do not use fixture intended words as replacement expected outputs or tune the checkpoint to them.

Export parity already PASSED for all eight fixtures, batches 1 and 8, in Node CPU and actual headless Edge CPU/WebGL. Largest JS probability error: 2.98e-7 at tolerance atol=1e-4/rtol=1e-4. Python SavedModel max error: 3.58e-7, atol=1e-6/rtol=1e-5. Chrome, extension CSP/backend compatibility and Member 3 preprocessing remain pending. No recognition or latency improvement is claimed. Historical Python CPU timings and cold browser tests are not an end-to-end extension latency benchmark.

## Verify this public package

From this directory, use an existing Python 3.11+ interpreter:

```powershell
python -B verify_package.py
python -B test_package.py
```

This standard-library-only check validates hashes, allowlist completeness, links, labels, current statuses and protected-content separation. It performs no inference, data reads outside this package or installs. Optional synthetic contract checks, with existing NumPy: `python -B test_reference.py`. Member 3's private fixture procedure is in TRANSFER_RULES.md; do not rerun conversion just to begin integration.

Exact public source/destination paths are in [PUBLIC_PR_ALLOWLIST.csv](PUBLIC_PR_ALLOWLIST.csv). [MANUAL_GIT_UPDATE.md](MANUAL_GIT_UPDATE.md) is for the owner to execute manually; no clone was changed and no Git commands were run. [EXPORT_REPRODUCTION.md](EXPORT_REPRODUCTION.md) records the frozen conversion route for Member 1. It is not an instruction to publish weights or regenerate fixtures.
