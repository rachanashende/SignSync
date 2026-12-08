// Raw take format shared by the recorder, its opt-in raw export and tools/replay_takes.js.
const POSE_KEPT = [11, 12, 13, 14, 15, 16]; // shoulders, elbows, wrists: the only pose points the model uses
const POSE_POINTS = 33;
export const RAW_TAKE_VERSION = 1;

const xyz = (points) => (points ? points.map((p) => [p.x, p.y, p.z]) : null);

// Keep pose points 11-16 at their original indices; every other pose point
// (face, hips, legs) is replaced by null so it is never stored.
function minimalPose(points) {
  if (!points) return null;
  return Array.from({ length: POSE_POINTS }, (_, i) => (POSE_KEPT.includes(i) ? [points[i].x, points[i].y, points[i].z] : null));
}

// frames: [{t, ok, left, right, pose}] with MediaPipe landmark lists.
export function toRaw(frames, { minimal = false } = {}) {
  return {
    timestamps_ms: frames.map((f) => f.t),
    inference_ok: frames.map((f) => f.ok),
    left_hand_present: frames.map((f) => Boolean(f.left)),
    right_hand_present: frames.map((f) => Boolean(f.right)),
    pose_present: frames.map((f) => Boolean(f.pose)),
    left_hand_landmarks: frames.map((f) => xyz(f.left)),
    right_hand_landmarks: frames.map((f) => xyz(f.right)),
    pose_landmarks: frames.map((f) => (minimal ? minimalPose(f.pose) : xyz(f.pose))),
  };
}

// The recorder's take gate: reject takes with hands in fewer than 1/3 of the frames.
// The 1/3 is PROVISIONAL. Takes labelled 'none' are kept, to record no-sign examples.
export function takeGate(raw, label) {
  const frames = raw.timestamps_ms.length;
  let withHands = 0;
  for (let i = 0; i < frames; i++) {
    if (raw.left_hand_present[i] || raw.right_hand_present[i]) withHands++;
  }
  const ok = frames > 0 && (label === 'none' || withHands >= frames / 3);
  return { ok, frames, withHands };
}

// The JSON object written for one take. No device, user or time-of-day data.
export function rawTakeRecord(label, raw, gate) {
  return { version: RAW_TAKE_VERSION, label, kept: gate.ok, pose_points_kept: POSE_KEPT, raw };
}
