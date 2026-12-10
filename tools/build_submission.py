"""Build the submission package from the committed tree (git archive HEAD) and refuse private content.

The package holds code, docs, report and aggregate results only. Model weights, labels copies,
fixtures, recorded takes, handoff/data folders and private zips must never be in it.

Usage:  python tools/build_submission.py [--out dist/SignSync_submission.zip] [--ref HEAD]
Exit code 1 (and the output is deleted) if anything forbidden is found.
"""
import argparse
import fnmatch
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# (reason, test on the archive path)
FORBIDDEN = [
    ("model folder", lambda p: p.startswith("extension/restricted_model/")),
    ("trainer folder", lambda p: p.startswith("extension/trainer/")),
    ("handoff folder", lambda p: "handoff/" in "/" + p or p.split("/")[0] == "handoff"),
    ("data folder", lambda p: p.split("/")[0] == "data" or "/data/" in "/" + p),
    ("weight shard (*.bin)", lambda p: p.endswith(".bin")),
    ("model.json", lambda p: p.rsplit("/", 1)[-1] == "model.json"),
    ("labels.json copy", lambda p: p.rsplit("/", 1)[-1] == "labels.json"),
    ("NumPy array (.npy/.npz)", lambda p: p.endswith((".npy", ".npz"))),
    ("model file (.keras/.h5/.tflite/.onnx/.task)", lambda p: p.endswith((".keras", ".h5", ".tflite", ".onnx", ".task"))),
    ("zip archive", lambda p: p.endswith(".zip")),
    ("private zip hash file", lambda p: p.rsplit("/", 1)[-1] == "ZIP_SHA256.txt"),
    ("private transfer manifest", lambda p: "PRIVATE_TRANSFER" in p),
    ("recorded takes / samples", lambda p: any(fnmatch.fnmatch(p.rsplit("/", 1)[-1], g) for g in
                                                ("raw-*.json", "signsync-samples-*.json", "signsync-threshold-*.csv", "case_*.json"))),
    ("vendored runtime / env", lambda p: p.split("/")[0] in (".venv", "node_modules") or p.startswith("extension/vendor/")
                                          or p.startswith("extension/models/")),
]


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--out", default=str(REPO / "dist" / "SignSync_submission.zip"))
    args = ap.parse_args(argv)

    out = Path(args.out).resolve()
    if REPO in out.parents and subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", str(out)]).returncode != 0:
        sys.exit(f"Refusing to write the package to a tracked location: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    commit = git("rev-parse", "--short", args.ref).strip()
    if git("status", "--porcelain", "--untracked-files=no").strip():
        print("NOTE: uncommitted changes to tracked files are NOT in the package (built from the commit only).")

    subprocess.run(["git", "-C", str(REPO), "archive", "--format=zip", f"--prefix=SignSync/", "-o", str(out), args.ref], check=True)

    with zipfile.ZipFile(out) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
    problems = []
    for i in infos:
        rel = i.filename.split("/", 1)[1] if "/" in i.filename else i.filename
        for reason, test in FORBIDDEN:
            if test(rel):
                problems.append(f"{reason}: {rel}")

    total = sum(i.file_size for i in infos)
    print(f"Package: {out}")
    print(f"Commit:  {commit}")
    print(f"{'bytes':>8}  path")
    for i in infos:
        print(f"{i.file_size:>8}  {i.filename}")
    print(f"{len(infos)} files, {total:,} bytes uncompressed, {out.stat().st_size:,} bytes zipped")

    if problems:
        out.unlink()
        print("\nFAILED: forbidden content in the committed tree; package deleted:", file=sys.stderr)
        for p in problems:
            print("  " + p, file=sys.stderr)
        sys.exit(1)
    print("OK: no weights, labels copies, fixtures, takes, handoff/, data/, trainer/ or private zips.")


if __name__ == "__main__":
    main()
