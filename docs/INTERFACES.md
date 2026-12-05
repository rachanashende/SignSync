# Interfaces

Based on the model owner's provisional handoff (ASL_CITIZEN_40_SHOULDER_XY_v1-PROVISIONAL).

| Item | Definition |
|---|---|
| Features 0-62 / 63-125 | Left hand / right hand, 21 points x XYZ |
| Features 126-143 | Pose points 11-16 x XYZ |
| Flags 144-148 | Left, right, pose present; inference ok; real frame |
| Sampling | 60 slots over the whole take, earlier frame wins ties, short takes zero-padded |
| Normalization | Shoulder-relative XY, applied once |
| Model input / output | float32 [1,60,149] / [1,40] softmax |
| Labels | labels.json, index_to_class |
| Recorder to Meet | chrome.storage.local key caption: {text, at} |
| Confidence threshold | 0.70, provisional and not validated |

## Open items
- Written clearance for sharing the model
- Real model loading and probability parity in Chrome
- The recorder uses a fixed 2 s countdown and 3 s take
- No trained idle class
