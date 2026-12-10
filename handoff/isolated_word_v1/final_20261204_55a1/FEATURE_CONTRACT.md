# Frozen isolated-word feature contract

Version `ASL_CITIZEN_40_SHOULDER_XY_v1-PROVISIONAL`; input `(B,60,149)` float32, output `(B,40)` softmax. This is not a continuous-sentence model. The same shape can have different semantics in other versions. `feature_indices.csv` enumerates every one of the149 zero-based positions; `labels.json` is exact, ordered and byte-identical to the frozen model's label file.

## Packing and orientation

-0..62: anatomical LEFT hand indices0..20 XYZ; point i at3*i.
-63..125: anatomical RIGHT hand indices0..20 XYZ; point i at63+3*i.
-126..143: pose11,12,13,14,15,16 XYZ in that order: left/right shoulders, left/right elbows, left/right wrists.
-144/145/146: left/right/pose group returned AND inference succeeded.
-147: inference succeeded.148: real source frame. All flags are float32 zero/one.

Hand0=wrist,1..4 thumb,5..8 index,9..12 middle,13..16 ring,17..20 little. Hand and pose wrists are separate estimates. The model does not contain explicit face points, bone vectors, joint angles or motion derivatives.

Camera/video inference is BGR→RGB with no horizontal flip. Anatomical handedness is not screen side. Preview may be mirrored AFTER inference/drawing; do not swap hands or flip numeric inputs to match a mirrored UI. Raw x is width-normalized, y height-normalized, top-left origin; x rightward/y downward. Out-of-frame coordinates remain numeric observations, not clipped. Hand z is wrist-relative; pose z is hip-midpoint-relative, smaller toward camera; neither is metric/common global depth.

## Shoulder-relative XY, once

On each real selected frame, use pose11/12.xy midpoint c and their Euclidean distance s in existing image-normalized XY. For present groups only: `(xy-c)/s`, reference/XY arithmetic float64 and final storage float32. Shoulders become approximately±.5 along their connecting direction. Z and flags remain unchanged. This is not rotation or aspect-ratio invariant, nor a common3D coordinate frame.

Whole-frame identity XY fallback if pose absent, s<=.001, computed reference nonfinite or transformed XY cannot fit float32. Nonfinite SOURCE data is rejected. Count each fallback reason. Do not propagate an old shoulder reference, clip, add wrist-centering, transform twice, or transform zero-filled absent blocks. Exact reference code is source-extracted and tested against the original functions and prepared arrays.

## Missingness

Absent group: its coordinates zero, group flag0; other groups unchanged. Failed inference: groups zero,147=0,148=1 (real UNKNOWN observation). Successful no-hand frame: hand flags0,147=148=1. Padding: all149 values zero, including148=0. A real coordinate can equal zero, so never infer absence from XYZ. Model Masking(0) masks fully zero padding, not real unknown frames. Presence is not per-landmark confidence/visibility. No trained idle class exists.

## Deterministic temporal sampling

Input timestamp array is nonempty, nonnegative, strictly increasing int64 milliseconds. Max timestamp is bounded by `(2**53-1)//59` for exact JS integer arithmetic. For T>=60 and k=0..59 define integer target numerator `q=59*t[0]+k*(t[T-1]-t[0])`; choose slot minimizing `abs(59*t[i]-q)`, choosing the EARLIER source slot on ties. Endpoints included; repeated slots possible; no interpolation. For T<60 retain every frame once and right-pad zeros to60, selected slots=-1 on padding. Use Float32Array/time-major flattening offset149*frame+feature. NPY files have headers; do not interpret the whole file directly as float data.

There is NO assumed four-second window. Offline timestamps are rounded source_index/reported_FPS estimates, repaired to previous+1, not recovered VFR presentation times. Webcam timestamps are rounded monotonic frame-arrival times, repaired strictly increasing. Consume supplied timestamps rather than inventing30FPS. Short clips retain cadence; long clips compress time. Current manual harness defaults300 frames/15s maximum, discarding incomplete over-limit recordings. This cap is not a model window definition. Global end-to-end sampling is not a causal continuous decoder.

## Numerical parity stages

Raw inputs: left/right(T,21,3), pose(T,33,3) float32 plus Boolean group/inference masks and int64 timestamps. `pre_resampling`: packed(T,149), identity XYZ. `pre_normalization`: selected/padded(60,149), identity XYZ. `final`: selected/padded(60,149), shoulder XY exactly once. `source_slots`:(60,)int64. Reference softmax:(40,)float32 in frozen label order, raw/uncalibrated.

Python stage parity is bitwise on all eight local real fixtures. For JS require exact slots, flags, label order and padding; report max absolute/relative feature error rather than assume bitwise equality across runtimes. Initial comparison tolerances: features atol1e-5/rtol1e-5; probabilities atol1e-4/rtol1e-4. These are provisional engineering tolerances, not accuracy thresholds. Check NaN/Inf, bounds and probability sums. GraphModel inference passed on all eight original webcam fixtures in Node CPU and actual headless Edge CPU/WebGL on 2026-12-04. Member 3 JavaScript preprocessing and Chrome extension integration remain PENDING. See VALIDATION_STATUS.json for scope.

## Provenance and limits

Reference functions are extracted from the existing converter, validator and shoulder transform; source SHA256 and the single namespace adaptation are in reference_sources.json. Models, original data and those functions were not modified. Future continuous recognition may need variable-length/chunk inputs, different channels, trained idle and sequence decoding; do not silently apply this contract to it.
