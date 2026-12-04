# Member 3 implementation checklist and acceptance gates

Record PASS/FAIL/BLOCKED, browser version, backend, fixture case, max error and first differing frame/feature for each gate. Do not substitute recognition correctness for numerical agreement. The rules below port the frozen reference; suggested UI safeguards are explicitly separate.

## A. Raw adapter and exact feature packing

- [ ] Parse NPY headers, endian, shape, C order and dtype; never view the NPY header as float data. Use an NPZ/ZIP reader or locally prepared private inputs, no public fixture hosting.
- [ ] Private raw storage has hands(T,21,3), pose_upper_landmarks(T,6,3), pose_indices=[11..16], Boolean masks/inference, frame indices and relative int64 timestamps. Map those six pose points explicitly. Python's compatibility adapter fills other pose slots with ignored zeros; these are not observed or invented joints. No facial points are needed.
- [ ] Pack anatomical LEFT XYZ offsets0..62; RIGHT63..125; pose11,12,13,14,15,16 XYZ126..143. Flags144/145/146 are present AND inference_ok;147 inference_ok;148 real source frame. Compare feature_indices.csv row by row.
- [ ] Every raw/intermediate numeric value is finite. Missing blocks are zeros with explicit flags; a zero-valued coordinate is not evidence of absence. Failure and successful absence remain distinct. Test real failed frame flags[0,0,0,0,1], successful no-hand flags[0,0,pose,1,1], padding all149 zeros.
- [ ] Infer on unmirrored RGB camera input. Mirror only the rendered preview; never swap anatomical hands or flip numerical x for display. Do not run a second detector for drawing. Match the existing Holistic schema; substituting a different detector requires separate team approval/parity work.

## B. Sequence buffering and resampling

- [ ] Keep timestamped observations plus source indices, masks and inference status together. Do not filter out absent hands or failed real frames to improve scores. Use monotonic frame-arrival milliseconds, rounded and repaired to previous+1 at ingestion, following the current harness. The resampler itself rejects duplicates/nonmonotonic, negative, empty or unsafe-integer timestamps. Consume private supplied timestamps unchanged. Bound times by floor((2^53-1)/59).
- [ ] Empty recording: no prediction. Start clears the previous segment; stop seals one isolated segment and predicts once. A single real frame pads but is not proof of a complete sign. Camera/model errors preserve an explicit not-ready/error state.
- [ ] T<60: each frame once in original order then all-zero right padding, source_slots=-1. No repeated-last-frame fill or stretching. Test T=1,37,58,59,60,61 plus a long irregular sequence.
- [ ] T>=60: for k0..59, q=59*t0+k*(tLast-t0); argmin abs(59*ti-q), earlier source slot wins ties. Include endpoints. Compare all60 slots exactly; no interpolation or assumed30FPS/four-second window.
- [ ] Bounded buffer: explicitly configure/report memory/recording limits and reject incomplete over-limit recordings rather than silently truncating an isolated sign. The Python harness's300-frame/15s cap is an implementation limit, not a model window. Test reset, stop twice, overflow, failed inference, source ordering and stale-result cancellation.
- [ ] If rolling UI is later added, label it experimental; global segment resampling is not a causal continuous decoder. Overlap must not emit repeated words or claim sentence recognition.

## C. Shoulder XY and preprocessing parity

- [ ] Match the three stages pre_resampling(T,149), pre_normalization(60,149), final(60,149) and source_slots. Pack with float32 storage, perform shoulder arithmetic in JS Number (float64), store transformed values as float32.
- [ ] On each real selected frame: midpoint of shoulders11/12 XY, scale their Euclidean distance in image-normalized XY. Transform present-group XY only: (point-origin)/scale. Do this once. No rotation, aspect-ratio correction, clipping, wrist-centering, learned scaling or common-depth normalization.
- [ ] Keep Z, flags, absent blocks and padding unchanged. Whole-frame identity fallback for missing pose, scale<=.001, invalid computed reference or float32 XY overflow; count reasons. Reject nonfinite source data. Test each fallback and ensure one overflowing present group preserves the WHOLE frame, not a partially transformed result.
- [ ] On all8 private cases: exact slots/flags/padding and fallback counts; intermediate/final features atol=1e-5, rtol=1e-5. Report maximum error and mismatch coordinates. No tolerance relaxation without team agreement. The right_missing-labelled case is not sustained right absence; use synthetic absent-right tests as well.

## D. Model and Chrome extension

- [ ] Confirm label bytes/hash and all40 ordered class names, frozen checkpoint/export hash identity and full shard inventory before loading. Do not switch checkpoints based on fixture outputs.
- [ ] After redistribution clearance, compare all40 probabilities on all8 final inputs with private softmax.npy/expected.json at atol=1e-4,rtol=1e-4, finite bounds and sum1 (abs tolerance1e-5). Top-class indices/labels must match; report near ties. Test batch1, optionally batch8. Dispose tensors/model correctly.
- [ ] Run JS RAW -> final -> model on those same cases after preprocessing gates pass. Final-array-only inference checks do not cover preprocessing.
- [ ] Test actual Google Chrome/unpacked extension in its intended inference context: packaged assets, MV3 CSP, selected backend, no remote executable code, all shards loading, denied/revoked camera permission, disconnected camera, model load failure, stop/restart and no stale result after clear/quit. Do not upload camera frames or fixtures or persist them by default.
- [ ] Record cold load/warm-up separately from steady-state model time, extraction time, preprocessing time, queue delay and sign-stop-to-result latency (median/P95 with counts/device/backend). No zero-latency assertion. Bound pending inference and drop/cancel stale UI results explicitly without changing sealed segment contents.
- [ ] UI safeguards proposal: manual isolated-sign mode first; abstain for empty/no-hand/not-ready segments, clearly mark incomplete recordings and low-confidence candidates. Document any UI confidence threshold separately; softmax is uncalibrated and no idle class is trained. Static postures/idle/unseen signs must not be presented as confidently recognized words by default. This is a UX safety proposal, not a validated idle detector.

Exit criterion: A-C and private8-case probability parity pass; actual Chrome extension failures are resolved or explicitly blocked; timings and recognition limitations are recorded. Member1/Member3 sign off on the version before integration release. Continuous sentences, fluent fingerspelling, automatic boundaries and idle/OOD detection remain separate future ML work.
