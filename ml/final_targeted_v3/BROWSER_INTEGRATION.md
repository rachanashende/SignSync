# Member3 browser integration

## Exact model lanes

The owner-local `local_inventory/MODEL_ARTIFACTS.json` lists absolute source paths,
model.json, every referenced shard, labels, normalization/calibration, bytes and
SHA256. No weight or learned normalization is included in public_source.

| Key in asset map | Type and input | Output | Local source root |
|---|---|---|---|
| word | GraphModel float32[N,60,471] |40 probabilities |results/evaluation/final_ml_sprint/run_20261207_v1/integration/tfjs_deduplicated/ |
| personal | LayersModel float32[N,1375] |11 probabilities |results/export_staging/focused_repair_v4_20261210_v1/components/ |
| overlay | LayersModel float32[N,1959] |16 probabilities |results/export_staging/final_targeted_20261210_v3/core_export/contrast/ |
| letters | LayersModel float32[N,288] |7 probabilities |results/export_staging/final_targeted_20261210_v3/core_export/letters/ |
| pair | LayersModel float32[N,288] |[M,T,OTHER] |results/export_staging/final_targeted_20261210_v3/tm_pair/ |

For LayersModel roots the actual JSON/shard live in `tfjs/`; normalization and
labels live beside that directory. Word scale is the existing local
`results/evaluation/final_ml_sprint/run_20261207_v1/integration/member3_package/train_scale.json`.
Word graph invocation is `executeAsync({landmarks: tensor}, 'Identity:0')`.
All other lanes use `predict`. Do not average lanes with different vocabularies.
Keep every index position from the matching labels JSON, including negative labels.

## Inputs and preprocessing

Use original unmirrored image-space XYZ, original width/height, anatomical
MediaPipe left/right identity and native strictly increasing integer milliseconds.
Never identify hand side by screen X; mirror the preview after inference only.
Each raw frame has21x3 left hand,21x3 right hand,33x3 pose, explicit presence flags
and inference_ok. Absent groups are zero arrays. Failed inference is explicitly
different from a successful no-hand observation. `frameFromLandmarks` zeroes all
unused pose joints, including facial positions; no face mesh is required.

The example accepts landmarks from the extension's existing tracking callback.
It does not create a MediaPipe detector. Verify that browser Tasks outputs map to
this contract; do not assume Python HolisticLandmarker has an identical JS API.
If using separate Hand/Pose tasks, verify timestamps/identity and raw-feature
parity first. Do not silently change landmark counts or substitute coordinates.

The word lane uses `word471_preprocess.mjs`: hand-local XYZ and shoulder-relative
XY, TRAIN454-channel RMS scale (no centering), clip+-20, explicit flags. Motion
positions228:454 and velocity flags465:470 are zero in the static word contract.
N<60 retains all real frames and right-pads zeros; otherwise timestamp-nearest
60 slots, earliest tie. No interpolation or fixed four-second assumption.

Personal1375 uses `quick_six_preprocess.mjs`: four native-time quarter means,
coordinate standard deviations, absolute velocities and mask rates. Use its own
mean/std and clip[-5,5]. Overlay1959 adds right-hand shape288 mean/std and motion8
via `motion_contrast_preprocess.mjs`; use the overlay's own mean/std, clip[-5,5].
The motion8 positions are median/p90 intrinsic hand speed, median/p90 MCP
orientation speed, median/p90 shoulder-relative wrist speed, and the two valid
adjacent-frame fractions. Velocity never bridges missingness or gaps>250ms.
For final strict gates: THIRTY needs intrinsic shape speed; AT_LOCATION needs
orientation speed AND wrist speed AND the learned circular-path floor. Load
decision_config, call circleTurn and decide; generic legacy route is not final routing.

Hand288 uses wrist-relative63 geometry,210 inter-joint distances and15 bend
cosines. Base letters use their own mean/std without clipping. M/T pair uses its
own mean/std with[-5,5] clipping. Only when base winner is M(index3) or T(index6),
redistribute base M+T mass using pair[M,T,OTHER] into indices3,6,1. Other winners
and their probabilities remain unchanged. Do not replace the seven-label mapping.

## Streaming/routing

Use `loadFinalV3(tf, assets, onUpdate)` with an explicit cleared asset map. Loader
refuses all unresolved authorization flags before requesting weights. This is a
rights guard, not permission: never change flags solely to make a demo run.

Feed serialized observations at no more than the native15Hz sampling budget.
The example owns an1800ms/80-frame bounded buffer, minimum8 frames/700ms,
>=350ms submissions and one sequence job. Keep capture timestamps, not Date.now
per model callback. Await observe; overlapping calls are dropped. Resolution
changes require explicit reset. Completed word evidence requires300ms stability;
quiet600ms releases duplicate-word suppression.

Process overlay first; confident targets avoid unnecessary word-ensemble work.
When overlay abstains/negative, use personal1375 fallback and then word40,
preserving negative/conflict handling and framing/hand-coverage checks. Suppress
legacy TODAY/ME/ARRIVE/THREE/THIRTY/AT predictions when targeted evidence is absent.

TaskGate requires learned letter context before the first letter; preserve
letter threshold.8/margin.25 and250ms hold. First-letter latency is not zero.
Committed fingerspelling blocks competing word/number emissions until genuine
OTHER release250ms or missing-hand500ms. Use LetterAccumulator: a held letter
is not duplicated; repeated letters need observed release. No dictionary or
BMSIT completion is allowed. Arbitrary strings of the five trained letters are
permitted; reliable full alphabet/J/Z or arbitrary-name recognition is unproven.

Before ALL recognizers, require an inference-successful geometry-valid hand.
When absent, report IDLE/NO HANDS, do not predict on absent-hand zeros, clear raw
windows, preserve committed captions and reject late results whose start_ms is
<=the latest absent timestamp. Also reject pre-reset async results. A pose alone
does not enable recognition. Hands-present idle rejection is still experimental.

Only accepted model tokens enter captions. `compose(events)` generates partial
rule-based drafts; ME/AT/COLLEGE and actual name/time events compose without
inserting missing names or numbers. MORNING supplies AM only in numeric contexts.
It is not a learned ASL-English translator; personalized AT remains unverified ASL.

## Chrome architecture and remaining ports

The workspace contains no extension implementation for matching exact message
names. The callback adapter is architecture-neutral: use it inside the existing
extension/offscreen module or worker; map onUpdate to the existing UI/caption
message format. Do not import Python into Chrome, inject remote scripts, or
change the December4 namespace. No manifest/clone edits were performed here.

Ported example: five-lane loading/preprocessing/inference, conservative routing,
idle/stale guards, buffering, basic stability/repeat controller and composition.
Python-only/reference: camera initialization, detector creation, OpenCV skeleton
preview/keyboard controls, guided training/evaluation, file/consent management,
export tooling and thread executor. Member3 must wire MediaPipe, target extension
CSP/worker/backend, skeleton UI and shutdown; verify tracking-failure UI separately.
Complete Python-to-extension temporal/controller parity and physical webcam
accuracy/latency are NOT validated by this source check. Do not report them passed.
