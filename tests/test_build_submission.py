import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from build_submission import FORBIDDEN


def caught(path):
    return [reason for reason, test in FORBIDDEN if test(path)]


def test_private_paths_are_refused():
    for p in ["extension/restricted_model/model.json", "extension/restricted_model/group1-shard1of3.bin",
              "x/labels.json", "handoff/a.txt", "docs/handoff/a.txt", "data/raw_takes/raw-hello-1.json",
              "case_01/final.npy", "a/raw_landmarks_minimal.npz", "member3_private_transfer_20261204.zip",
              "ZIP_SHA256.txt", "extension/trainer/train.js", "extension/models/holistic_landmarker.task",
              "signsync-threshold-1.csv", "case_01.json", "extension/vendor/tfjs/tf.min.js"]:
        assert caught(p), p


def test_code_and_docs_pass():
    for p in ["README.md", "docs/TEST_RESULTS.md", "extension/lib/preprocess.js", "extension/manifest.json",
              "tools/replay/npy.js", "preprocessing/preprocess.py", "tests/package.json"]:
        assert not caught(p), p
