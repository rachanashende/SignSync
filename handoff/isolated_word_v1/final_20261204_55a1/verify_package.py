"""Check the final PUBLIC handoff only; stdlib, no inference or private reads."""
import csv
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PREFIX = 'handoff/isolated_word_v1/final_20261204_55a1/'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def safe_path(relative):
    path = (HERE / relative).resolve()
    if not path.is_relative_to(HERE) or path == HERE:
        raise ValueError('Path escapes public package')
    return path


def verify():
    manifest = read(HERE / 'artifact_manifest.json')
    observed = {p.relative_to(HERE).as_posix() for p in HERE.rglob('*') if p.is_file()
                and '__pycache__' not in p.parts}
    expected = set(manifest['files']) | {'artifact_manifest.json'}
    if observed != expected:
        raise ValueError('Unlisted/missing public files: ' + str(observed ^ expected))
    for name, item in manifest['files'].items():
        path = safe_path(name)
        if path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
            raise ValueError('Artifact mismatch: ' + name)
    forbidden = {'.npy', '.npz', '.bin', '.keras', '.task', '.mp4', '.pb', '.tgz'}
    if any(Path(p).suffix in forbidden or Path(p).name == 'model.json' for p in expected):
        raise ValueError('Restricted payload in public package')
    with (HERE / 'PUBLIC_PR_ALLOWLIST.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(expected) or len({r['source_project_relative'] for r in rows}) != len(rows):
        raise ValueError('Incomplete or duplicate public allowlist')
    for row in rows:
        source, dest = row['source_project_relative'], row['destination_clone_relative']
        if source != dest or not source.startswith(PREFIX) or source[len(PREFIX):] not in expected:
            raise ValueError('Invalid public source/destination')
        if row['sharing'] != 'PUBLIC_REFERENCE_DOCS_CODE_LABELS_ONLY':
            raise ValueError('Invalid public sharing lane')
    with (HERE / 'feature_indices.csv').open(newline='', encoding='utf-8') as stream:
        features = list(csv.DictReader(stream))
    if len(features) != 149:
        raise ValueError('Expected all149 feature positions')
    labels = read(HERE / 'labels.json')
    names = labels['index_to_class']
    if len(names) != 40 or len(set(names)) != 40 or labels['class_to_index'] != {v:i for i,v in enumerate(names)}:
        raise ValueError('Invalid frozen label order')
    status = read(HERE / 'VALIDATION_STATUS.json')
    if sha(HERE / 'labels.json') != status['ordered_labels_sha256']:
        raise ValueError('Frozen label identity mismatch')
    if status['member3_js_preprocessing'] != 'PENDING' or status['chrome_extension'] != 'PENDING':
        raise ValueError('Unsupported integration success claim')
    if status['model_redistribution'] != 'UNRESOLVED_KEEP_WEIGHTS_LOCAL':
        raise ValueError('Unsupported model sharing clearance')
    if any(status['model_inference'][key] != 'PASS' for key in ('python_savedmodel','node_cpu','edge_cpu','edge_webgl')):
        raise ValueError('Current export verification status mismatch')
    model = read(HERE / 'model_contract.json')
    if model['input']['shape'] != [None,60,149] or model['output']['shape'] != [None,40]:
        raise ValueError('Model interface mismatch')
    if model['graph_model']['weights_included'] or model['trained_idle_class']:
        raise ValueError('Incorrect model capability/sharing statement')
    for file in HERE.glob('*.md'):
        text = file.read_text(encoding='utf-8')
        for target in re.findall(r'\]\(([^)]+)\)', text):
            if not target.startswith(('https://','http://','#')) and not safe_path(target.split('#')[0]).is_file():
                raise ValueError('Broken documentation link: ' + target)
    stale_claims = ('export is blocked because compatible tooling', 'JS preprocessing and exported inference remain UNVERIFIED')
    if any(s in p.read_text(encoding='utf-8') for p in HERE.glob('*.md') for s in stale_claims):
        raise ValueError('Outdated status instructions')
    return dict(passed=True,public_files=len(expected),public_bytes=sum(safe_path(p).stat().st_size for p in expected),
                labels=40,feature_positions=149,private_or_model_payloads=0,
                public_allowlist_complete=True,local_links_valid=True,manifest_self_sha256=sha(HERE/'artifact_manifest.json'))


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
