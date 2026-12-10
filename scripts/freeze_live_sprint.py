"""Pin selected development candidates BEFORE a new personal camera check."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_FILES = ('auto_asl_webcam.py', 'webcam_framing_gate.py', 'guided_asl_check.py',
                 'asl_streaming.py', 'asl_ctc_runtime.py')


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''): value.update(block)
    return value.hexdigest()


def freeze(word_candidate, ctc_candidate, output):
    if output.exists(): raise FileExistsError('Existing freeze preserved')
    pins = {}
    for candidate in (word_candidate, ctc_candidate):
        config = json.loads(candidate.read_text())
        for name, digest in config['pins'].items():
            if sha(name) != digest: raise ValueError('Candidate artifact changed: ' + name)
            pins[str(Path(name).resolve())] = digest
        for key in ('model', 'labels', 'tokenizer', 'scale'):
            if key in config: pins[str(Path(config[key]).resolve())] = sha(config[key])
        pins[str(candidate.resolve())] = sha(candidate)
    for name in RUNTIME_FILES:
        path = ROOT / 'scripts' / name; pins[str(path)] = sha(path)
    value = dict(word_candidate=str(word_candidate.resolve()), ctc_candidate=str(ctc_candidate.resolve()),
                 created_utc=datetime.now(timezone.utc).isoformat(), pins=pins,
                 selection='TRAIN/VAL development only; no new camera outcomes used for selection',
                 thresholds=dict(confidence=.6, margin=.15, hand_coverage=.5, framing_coverage=.5),
                 scope='Known-owner self-reported development check, NOT independent or expert-verified ASL accuracy',
                 further_tuning_on_this_check=False, no_media_or_landmarks_saved=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as f: json.dump(value, f, indent=2)
    return value


def verify(path, word_candidate, ctc_candidate):
    value = json.loads(path.read_text())
    if Path(value['word_candidate']).resolve() != word_candidate.resolve() or Path(value['ctc_candidate']).resolve() != ctc_candidate.resolve():
        raise ValueError('Launch candidates differ from pre-camera freeze')
    for name, digest in value['pins'].items():
        if sha(name) != digest: raise ValueError('Frozen camera-check artifact changed: ' + name)
    return value


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--word-candidate', type=Path, required=True)
    p.add_argument('--ctc-candidate', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); result = freeze(a.word_candidate, a.ctc_candidate, a.output)
    print(json.dumps(dict(freeze=str(a.output), pinned_files=len(result['pins'])), indent=2))
