# Sharing lanes and private transfer

1. **Public PR:** only paths listed in PUBLIC_PR_ALLOWLIST.csv. No arrays, fixture recordings, individual webcam predictions, model.json, weights, SavedModel, .keras, MediaPipe task bundle or environment files. This package proposes project-authored docs/reference code and functional labels; it does not create a repository license. The owner must confirm the project's code-sharing policy and preserve applicable notices.
2. **Team only:** the completed privacy-minimized original webcam package (67 files, 8 cases) may be sent manually to Member3 for consented project numerical testing. No public PR/upload or onward sharing. Motion remains potentially identifying even after direct identifiers/face coordinates are removed. Consent evidence and original recordings stay with Member1. This consent does not clear model rights.
3. **Restricted model artifacts:** frozen .keras, staged weights/probes, SavedModel and GraphModel remain local pending redistribution clearance. Do not transfer them with the team fixture package or include them in a PR/release, even a private PR. Written licensor clarification or qualified institutional rights review must establish the permitted sharing scope first.

Owner-local PRIVATE_TRANSFER_INSTRUCTIONS.md and PRIVATE_TRANSFER_MANIFEST.csv are under the new finalization report directory, outside this public package. They give exact source/recipient-relative paths and hashes. No transfers were performed. Use that inventory to copy only the existing minimized fixture package through a team-approved private channel; verify checksums at receipt. Keep its sharing_policy.json and artifact_manifest.json attached. Do not send the original capture session, consent forms, UUID/camera metadata, export staging directory, browser profiles or individual-recording audit reports.

The private package's older README/FEATURE_CONTRACT/model_contract contain historical export status. Transfer the byte-identical fixture package together with THIS final public package; the new README and VALIDATION_STATUS.json supersede only those old status statements. Do not edit protected private originals or regenerate arrays. Current truth: GraphModel inference parity PASSED in Node/Edge; Member3 JS preprocessing/Chrome extension PENDING; model redistribution UNRESOLVED.

At receipt, Member3 verifies this public package, then in the private package uses an existing NumPy environment:

```powershell
python -B verify_package.py verify --package .
```

This existing private verifier checks raw adapter/stage integrity without model weights. Cached expected vectors remain available for later inference parity once model transfer is cleared. Current coverage includes normal/long, missing-left and short/padded recordings (2 and23 padded rows); right_missing is only partial coverage. Do not fabricate replacement captures or call the intended-label disagreements preprocessing failures.

Model licensing status is based on the existing project review of [ASL Citizen terms](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/). Those terms did not establish explicit trained-model redistribution permission. This is unresolved, not an assertion that all user-trained models are prohibited. No fresh legal clearance was inferred from successful conversion.
