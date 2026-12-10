"""Audit official ASL Citizen split CSVs without acquiring any videos.

python -B scripts/prepare_asl_citizen_metadata.py --fetch-metadata
python -B scripts/prepare_asl_citizen_metadata.py --metadata-dir <saved CSV folder> --output <fresh folder>

Default is OFFLINE. --fetch-metadata reads only the ZIP directory + three CSVs
via verified HTTP ranges. Refuses whole-file responses and enforces byte caps.
Reports English-token candidates, NEVER approved semantic mappings to WLASL.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from urllib.request import Request, urlopen
import zipfile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_URL = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
WORDS = ("book", "drink", "computer", "before", "chair", "go", "clothes", "who", "help", "yes")
SPLITS = ("train", "val", "test")
REQUIRED = ("Participant ID", "Video file", "Gloss", "ASL-LEX Code")


class RangeFile(io.RawIOBase):
    """Seekable read-only HTTP file; bounded even if a server ignores Range."""
    def __init__(self, url=ARCHIVE_URL, timeout=30, max_bytes=32 * 1024**2, opener=urlopen, max_requests=40):
        self.url, self.timeout, self.max_bytes, self.opener = url, timeout, max_bytes, opener
        self.max_requests = max_requests
        self.position, self.received, self.requests = 0, 0, []
        with opener(Request(url, method="HEAD", headers={"Accept-Encoding": "identity"}), timeout=timeout) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers.get("ETag", "")
            self.last_modified = response.headers.get("Last-Modified", "")
        if self.size <= 0:
            raise ValueError("No positive archive size in HEAD response.")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("Unsupported seek mode.")
        position = offset + (0 if whence == 0 else self.position if whence == 1 else self.size)
        if not 0 <= position <= self.size:
            raise ValueError("Invalid archive seek.")
        self.position = position
        return position

    def read(self, size=-1):
        size = min(self.size - self.position, size if size >= 0 else self.size - self.position)
        if not size:
            return b""
        if size > 16 * 1024**2 or self.received + size > self.max_bytes or len(self.requests) >= self.max_requests:
            raise ValueError("Metadata-only request/byte budget exceeded; refusing download.")
        start, end = self.position, self.position + size - 1
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        if self.etag:
            headers["If-Range"] = self.etag
        with self.opener(Request(self.url, headers=headers), timeout=self.timeout) as response:
            expected = f"bytes {start}-{end}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("Server ignored/changed byte range; response body was NOT read.")
            if self.etag and response.headers.get("ETag") != self.etag:
                raise ValueError("Archive changed during metadata acquisition.")
            data = response.read(size + 1)
            if len(data) != size:
                raise ValueError("Truncated or oversized range response.")
        self.position += size
        self.received += size
        self.requests.append(dict(start=start, end=end, received=size))
        return data


def fetch_metadata(destination):
    if destination.exists():
        raise FileExistsError(f"Preserving existing metadata: {destination}")
    remote = RangeFile()
    with zipfile.ZipFile(remote) as archive:
        names = archive.namelist()
        print(f"ZIP entries={len(names)}; reading ONLY split CSVs.", flush=True)
        selected = {}
        for split in SPLITS:
            matches = [name for name in names if name.endswith(f"/splits/{split}.csv")]
            if len(matches) != 1:
                raise ValueError(f"Expected one {split}.csv; found {matches}")
            info = archive.getinfo(matches[0])
            if info.file_size > 12 * 1024**2 or info.compress_size > 8 * 1024**2:
                raise ValueError("Unexpectedly large split metadata; refusing extraction.")
            selected[split] = (matches[0], archive.read(info))  # zipfile checks CRC
        videos = [info for info in archive.infolist() if info.filename.lower().endswith(".mp4")]
        video_sizes = {PurePosixPath(info.filename).name: dict(member=info.filename, bytes=info.file_size,
            compressed_bytes=info.compress_size, crc32=f"{info.CRC:08x}") for info in videos}
        stats = dict(url=ARCHIVE_URL, size_bytes=remote.size, etag=remote.etag, last_modified=remote.last_modified,
                     bytes_received=remote.received, range_requests=remote.requests,
                     archive_entries=len(names), mp4_members=len(videos),
                     total_uncompressed_bytes=sum(info.file_size for info in archive.infolist()),
                     csv_members={split: name for split, (name, _) in selected.items()},
                     video_sizes=video_sizes)
    destination.mkdir(parents=True, exist_ok=False)
    for split, (_, data) in selected.items():
        with (destination / f"{split}.csv").open("xb") as stream:
            stream.write(data)
    with (destination / "access_provenance.json").open("x", encoding="utf-8") as stream:
        json.dump(stats, stream, indent=2)
    return stats


def load_splits(folder):
    rows, signer_sets, files = [], {}, {}
    for split in SPLITS:
        path = folder / f"{split}.csv"
        content = path.read_bytes()
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
        if not set(REQUIRED).issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: unexpected columns {reader.fieldnames}; expected {REQUIRED}")
        current = []
        for index, row in enumerate(reader, 2):
            if any(not (row.get(key) or "").strip() for key in REQUIRED):
                raise ValueError(f"{path}:{index}: missing required metadata")
            filename = row["Video file"]
            if PurePosixPath(filename).name != filename or "\\" in filename or ":" in filename or not filename.endswith(".mp4"):
                raise ValueError(f"Unsafe/unexpected video filename: {filename}")
            current.append(dict(split=split, signer_id=row["Participant ID"], video_file=filename,
                                gloss=row["Gloss"], asl_lex_code=row["ASL-LEX Code"]))
        rows.extend(current)
        signer_sets[split] = {row["signer_id"] for row in current}
        files[path.name] = dict(sha256=hashlib.sha256(content).hexdigest(), rows=len(current), columns=reader.fieldnames)
    ids = [row["video_file"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate video filenames within/across official split CSVs.")
    overlaps = {f"{left}_{right}": sorted(signer_sets[left] & signer_sets[right]) for left, right in (("train", "val"), ("train", "test"), ("val", "test"))}
    if any(overlaps.values()):
        raise ValueError(f"Official split signer overlap: {overlaps}")
    return rows, dict(files=files, split_signers={key: sorted(value) for key, value in signer_sets.items()}, signer_overlap=overlaps)


def candidate_match(word, gloss):
    # Token/name matching proposes candidates only; a signer must verify meaning/variant.
    return word.upper() in re.findall(r"[A-Z]+", gloss.upper())


def coverage_rows(rows):
    result = []
    for word in WORDS:
        candidates = sorted({row["gloss"] for row in rows if candidate_match(word, row["gloss"])})
        for gloss in candidates or [""]:
            selected = [row for row in rows if row["gloss"] == gloss]
            record = dict(requested_word=word, citizen_gloss=gloss,
                asl_lex_codes=";".join(sorted({row["asl_lex_code"] for row in selected})),
                match_status="lexical_candidate_SEMANTICS_UNVERIFIED" if gloss else "NO_TOKEN_MATCH",
                semantic_mapping_approved=False, total_videos=len(selected),
                total_signers=len({row["signer_id"] for row in selected}))
            for split in SPLITS:
                subset = [row for row in selected if row["split"] == split]
                record[f"{split}_videos"] = len(subset)
                record[f"{split}_signers"] = len({row["signer_id"] for row in subset})
            result.append(record)
    return result


def write_csv(path, rows):
    if not rows:
        return
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(folder, output):
    names = ("word_coverage.csv", "sign_catalog.csv", "candidate_instances.csv", "metadata_audit.json")
    if any((output / name).exists() for name in names):
        raise FileExistsError("Metadata audit outputs exist; choose a fresh --output directory. No overwrite supported.")
    rows, checks = load_splits(folder)
    output.mkdir(parents=True, exist_ok=True)
    coverage = coverage_rows(rows)
    write_csv(output / "word_coverage.csv", coverage)
    catalog = []
    for gloss in sorted({row["gloss"] for row in rows}):
        matches = [row for row in rows if row["gloss"] == gloss]
        catalog.append(dict(citizen_gloss=gloss, asl_lex_codes=";".join(sorted({row["asl_lex_code"] for row in matches})),
                            videos=len(matches), signers=len({row["signer_id"] for row in matches})))
    write_csv(output / "sign_catalog.csv", catalog)
    selected = [dict(row, requested_word=";".join(word for word in WORDS if candidate_match(word, row["gloss"])),
                     semantic_mapping_approved=False) for row in rows if any(candidate_match(word, row["gloss"]) for word in WORDS)]
    write_csv(output / "candidate_instances.csv", selected)
    checks.update(status="METADATA_VERIFIED / SEMANTIC MAPPINGS PROVISIONAL", created_utc=datetime.now(timezone.utc).isoformat(),
                  instances=len(rows), glosses=len(catalog), signers=len({row["signer_id"] for row in rows}),
                  split_counts=dict(Counter(row["split"] for row in rows)), candidate_instances=len(selected),
                  free_disk_bytes=shutil.disk_usage(output).free, videos_downloaded=0,
                  note="No videos decoded/verified; no semantic equivalence to WLASL approved; original splits retained.")
    with (output / "metadata_audit.json").open("x", encoding="utf-8") as stream:
        json.dump(checks, stream, indent=2)
    print(json.dumps({key: checks[key] for key in ("instances", "glosses", "signers", "split_counts", "candidate_instances", "free_disk_bytes")}))
    for row in coverage:
        print(row)
    return checks


def verify(folder, output):
    """Offline verification of stored CSV bytes and derived lexical coverage."""
    rows, checks = load_splits(folder)
    saved = json.loads((output / "metadata_audit.json").read_text(encoding="utf-8"))
    if checks["files"] != saved["files"] or checks["split_signers"] != saved["split_signers"]:
        raise ValueError("Stored metadata checksums/signers differ from the audited snapshot.")
    with (output / "word_coverage.csv").open(encoding="utf-8", newline="") as stream:
        actual = list(csv.DictReader(stream))
    expected = [{key: str(value) for key, value in row.items()} for row in coverage_rows(rows)]
    if actual != expected:
        raise ValueError("Saved coverage differs from original split metadata.")
    print(f"PASS: {len(rows)} metadata rows; {len(actual)} lexical candidates; no signer overlap. Read-only verification.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-metadata", action="store_true", help="Explicitly request bounded ZIP ranges; no videos.")
    parser.add_argument("--verify", action="store_true", help="Offline read-only verification of existing metadata/coverage.")
    parser.add_argument("--metadata-dir", type=Path, default=ROOT / "results/evaluation/dataset_selection/metadata")
    parser.add_argument("--output", type=Path, default=ROOT / "results/evaluation/dataset_selection")
    args = parser.parse_args()
    try:
        if args.verify and args.fetch_metadata:
            raise ValueError("--verify is offline; do not combine it with --fetch-metadata.")
        if args.verify:
            verify(args.metadata_dir, args.output)
            return 0
        if args.fetch_metadata:
            fetch_metadata(args.metadata_dir)
        prepare(args.metadata_dir, args.output)
        return 0
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
