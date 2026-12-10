"""Review-first ASL Citizen acquisition. Default is offline/dry-run.

--review-previews --download: at most ONE training video per lexical candidate.
--download-approved --download: explicit bulk mode, blocked until all mappings
are resolved and exactly one candidate per word has documented human approval.
No inference, training, WLASL writes, or overwrite option.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from urllib.error import HTTPError, URLError
from uuid import uuid4
import zipfile
import zlib

import prepare_asl_citizen_metadata as metadata
from inspect_videos import inspect_video


ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "results/evaluation/dataset_selection"
REVIEW = ROOT / "results/evaluation/asl_citizen_acquisition"
DATA = ROOT / "dataset/asl_citizen/v1.0"
DECISIONS = {"APPROVED", "REJECTED", "NEEDS_REVIEW", ""}
EDITABLE = {"human_decision", "reviewer", "notes"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if rows:
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def source_context(selection):
    metadata.verify(selection / "metadata", selection)
    rows, checks = metadata.load_splits(selection / "metadata")
    access = json.loads((selection / "metadata/access_provenance.json").read_text(encoding="utf-8"))
    if access["url"] != metadata.ARCHIVE_URL or not access.get("etag"):
        raise ValueError("Missing/unexpected official archive provenance.")
    snapshot = hashlib.sha256(json.dumps(checks["files"], sort_keys=True).encode()).hexdigest()
    return rows, access, snapshot


def preview_candidates(rows):
    candidates = metadata.coverage_rows(rows)
    chosen = []
    for candidate in candidates:
        matches = sorted((row for row in rows if row["gloss"] == candidate["citizen_gloss"] and row["split"] == "train"),
                         key=lambda row: row["video_file"])
        if not matches:
            raise ValueError(f"No training preview for {candidate['citizen_gloss']}")
        chosen.append((candidate, matches[0]))
    return chosen


def package_rows(rows, access, snapshot, data_dir):
    package = []
    for candidate, preview in preview_candidates(rows):
        info = access["video_sizes"][preview["video_file"]]
        package.append(dict(requested_word=candidate["requested_word"], citizen_gloss=preview["gloss"],
            asl_lex_code=preview["asl_lex_code"], official_description="NOT PROVIDED in official split CSVs; label/code only",
            official_source_url=metadata.ARCHIVE_URL, archive_member=info["member"],
            preview_video_file=preview["video_file"], preview_split="train", preview_signer_id=preview["signer_id"],
            preview_path=str((data_dir / "review_clips" / preview["gloss"] / preview["video_file"]).resolve()),
            metadata_snapshot_sha256=snapshot, archive_etag=access["etag"],
            train_videos=candidate["train_videos"], val_videos=candidate["val_videos"], test_videos=candidate["test_videos"],
            train_signers=candidate["train_signers"], val_signers=candidate["val_signers"], test_signers=candidate["test_signers"],
            human_decision="NEEDS_REVIEW", reviewer="", notes=""))
    return package


def validate_package(actual, expected, require_approval=False):
    expected_by_gloss = {row["citizen_gloss"]: row for row in expected}
    if len(actual) != len(expected) or len({row.get("citizen_gloss") for row in actual}) != len(actual):
        raise ValueError("Review must contain exactly one row per verified candidate, including both DRINK entries.")
    for row in actual:
        original = expected_by_gloss.get(row.get("citizen_gloss"))
        if original is None or set(row) != set(original):
            raise ValueError("Unknown candidate or changed review schema.")
        for key in set(original) - EDITABLE:
            if str(row[key]) != str(original[key]):
                raise ValueError(f"Changed metadata/provenance field {key}: {row.get('citizen_gloss')}")
        if row["human_decision"] not in DECISIONS:
            raise ValueError("Decision must be APPROVED, REJECTED or NEEDS_REVIEW; empty is NOT approval.")
        if row["human_decision"] in ("APPROVED", "REJECTED") and (not row["reviewer"].strip() or not row["notes"].strip()):
            raise ValueError("Final decisions require reviewer and notes describing meaning/variant evidence.")
    if require_approval:
        pending = [row["citizen_gloss"] for row in actual if row["human_decision"] in ("", "NEEDS_REVIEW")]
        if pending:
            raise ValueError("BULK BLOCKED: unresolved candidates: " + ", ".join(pending))
        for word in metadata.WORDS:
            approved = [row for row in actual if row["requested_word"] == word and row["human_decision"] == "APPROVED"]
            if len(approved) != 1:
                raise ValueError(f"BULK BLOCKED: {word} needs exactly one approved candidate; no automatic variant merge/substitution.")


def create_package(path, expected):
    if path.exists():
        actual = read_csv(path)
        validate_package(actual, expected)
        return actual
    path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(path, expected)
    return expected


def approved_targets(rows, review, expected):
    validate_package(review, expected, require_approval=True)  # MUST precede network/disk writes
    glosses = {row["citizen_gloss"] for row in review if row["human_decision"] == "APPROVED"}
    return sorted((row for row in rows if row["gloss"] in glosses), key=lambda row: (metadata.SPLITS.index(row["split"]), row["gloss"], row["video_file"]))


def validate_local(path, expected):
    if not path.is_file() or path.stat().st_size != expected["bytes"]:
        raise ValueError("Missing file or byte-length mismatch.")
    data = path.read_bytes()
    if f"{zlib.crc32(data) & 0xffffffff:08x}" != expected["crc32"]:
        raise ValueError("Local CRC differs from official ZIP member.")
    result = inspect_video(path)
    if (not result["valid"] or not result["fps"] or result["fps"] <= 0 or
        not result["total_frame_count"] or result["total_frame_count"] <= 0):
        raise ValueError("Invalid video: " + result.get("errors", "invalid FPS/frame count"))
    return dict(sha256=hashlib.sha256(data).hexdigest(), **result)


def extract_member(archive, row, expected, destination):
    info = archive.getinfo(expected["member"])
    if (Path(info.filename).name != row["video_file"] or info.file_size != expected["bytes"] or
        info.compress_size != expected["compressed_bytes"] or f"{info.CRC:08x}" != expected["crc32"]):
        raise ValueError("Live ZIP member differs from verified metadata snapshot.")
    if info.file_size > 16 * 1024**2 or info.compress_size > 8 * 1024**2:
        raise ValueError("Member exceeds small-batch per-file safety cap.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name("." + destination.stem + "." + uuid4().hex + ".part.mp4")
    try:
        data = archive.read(info)  # deflate/ZIP64 and CRC verified by zipfile
        if len(data) != info.file_size:
            raise ValueError("Incomplete ZIP member.")
        with temporary.open("xb") as stream:
            stream.write(data)
        validation = validate_local(temporary, expected)
        destination.hardlink_to(temporary)  # atomic publication, fails rather than overwrites
        return validation
    finally:
        temporary.unlink(missing_ok=True)  # only this invocation's uniquely named partial


def load_history(path):
    if not path.exists():
        return []
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            records.append(json.loads(line))
        except ValueError as error:
            raise ValueError(f"Corrupt manifest line {number}; preserve and investigate: {error}") from error
    return records


def resume_record(path, row, expected, history, purpose, etag):
    if not path.exists():
        return None
    validation = validate_local(path, expected)
    successes = [record for record in history if record.get("status") in ("downloaded", "already_verified")
                 and record.get("video_file") == row["video_file"] and record.get("purpose") == purpose]
    if not successes:
        raise ValueError("Existing file lacks a successful acquisition record; preserved for investigation.")
    previous = successes[-1]
    if (any(previous.get(key) != row[key] for key in ("gloss", "split", "signer_id", "asl_lex_code")) or
        previous.get("sha256") != validation["sha256"] or previous.get("archive_etag") != etag or
        previous.get("saved_path") != str(path.resolve())):
        raise ValueError("Existing manifest identity/hash/provenance mismatch; no overwrite permitted.")
    return validation


def transient(error):
    if isinstance(error, HTTPError):
        return error.code in (408, 429) or 500 <= error.code < 600
    return isinstance(error, (URLError, TimeoutError, ConnectionError, OSError, zipfile.BadZipFile))


def acquire(targets, access, data_dir, purpose, review_path, retries=1, timeout=30, limit=5):
    """Five files/remote session retain the existing 32 MiB / 40 request caps."""
    if purpose == "approved_videos":
        official, _, snapshot = source_context(SELECTION)
        expected_review = package_rows(official, access, snapshot, data_dir)
        allowed = approved_targets(official, read_csv(review_path), expected_review)
        if any(row not in allowed for row in targets):
            raise ValueError("Target is outside the explicitly approved official selection.")
    elif purpose != "review_clips" or any(row["split"] != "train" for row in targets) or len({row["gloss"] for row in targets}) != len(targets) or len(targets) > 11:
        raise ValueError("Review-only acquisition permits one training clip per candidate, at most eleven.")
    data_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(data_dir).free
    required = sum(access["video_sizes"][row["video_file"]]["bytes"] for row in targets) * 2 + 512 * 1024**2
    if free < required:
        raise ValueError(f"Insufficient disk: need {required} bytes including reserve, available {free}.")
    manifest = data_dir / "acquisition" / f"{purpose}_attempts.jsonl"
    history = load_history(manifest)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8]
    output = data_dir / "acquisition/runs" / run_id
    output.mkdir(parents=True, exist_ok=False)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    outcomes = []

    def record(row, destination, status, error="", validation=None, attempts=0):
        result = dict(run_id=run_id, timestamp_utc=datetime.now(timezone.utc).isoformat(), purpose=purpose,
            **row, status=status, error=error, attempts=attempts, saved_path=str(destination.resolve()),
            archive_url=metadata.ARCHIVE_URL, archive_etag=access["etag"], archive_member=access["video_sizes"][row["video_file"]]["member"],
            review_file_sha256=digest(review_path), expected_bytes=access["video_sizes"][row["video_file"]]["bytes"],
            expected_crc32=access["video_sizes"][row["video_file"]]["crc32"], **(validation or {}))
        with manifest.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, allow_nan=False) + "\n")
        history.append(result)
        outcomes.append(result)
        print(f"{status}: {row['gloss']} / {row['video_file']} {error}", flush=True)

    pending = []
    for row in targets:
        destination = data_dir / purpose / row["gloss"] / row["video_file"]
        expected = access["video_sizes"][row["video_file"]]
        try:
            validation = resume_record(destination, row, expected, history, purpose, access["etag"])
            if validation is not None:
                record(row, destination, "already_verified", validation=validation)
            else:
                pending.append((row, destination))
        except (OSError, ValueError) as error:
            record(row, destination, "existing_conflict", str(error))
    for row, destination in pending[limit:]:
        record(row, destination, "not_attempted_limit", "New-attempt batch limit; no network request for this clip.")
    pending = pending[:limit]  # verified skips do not consume the next batch's acquisition budget
    for start in range(0, len(pending), 5):
        batch = pending[start:start + 5]
        remote = archive = None
        try:
            # One central directory per five previews avoids enlarging metadata-reader caps.
            remote = metadata.RangeFile(timeout=timeout)
            if remote.etag != access["etag"] or remote.size != access["size_bytes"]:
                raise ValueError("Official archive changed; require a fresh metadata audit first.")
            archive = zipfile.ZipFile(remote)
            for row, destination in batch:
                for attempt in range(retries + 1):
                    try:
                        validation = extract_member(archive, row, access["video_sizes"][row["video_file"]], destination)
                        record(row, destination, "downloaded", validation=validation, attempts=attempt + 1)
                        break
                    except (OSError, ValueError, KeyError, zipfile.BadZipFile, EOFError) as error:
                        if attempt < retries and transient(error):
                            time.sleep(1 + attempt)
                            continue
                        record(row, destination, "failed", f"{type(error).__name__}: {error}", attempts=attempt + 1)
                        break
        except (OSError, ValueError, zipfile.BadZipFile) as error:
            recorded = {result["video_file"] for result in outcomes}
            for row, destination in batch:
                if row["video_file"] not in recorded:
                    record(row, destination, "failed", f"Archive access: {type(error).__name__}: {error}")
        finally:
            if archive:
                archive.close()
            if remote:
                with (output / f"ranges_batch_{start // 5}.json").open("x", encoding="utf-8") as stream:
                    json.dump(dict(bytes_received=remote.received, requests=remote.requests), stream, indent=2)
    for category, statuses in (("successful", {"downloaded"}), ("failed", {"failed", "existing_conflict"}), ("skipped", {"already_verified", "not_attempted_limit"})):
        selected = [result for result in outcomes if result["status"] in statuses]
        if selected:
            write_csv(output / f"{category}.csv", selected)
        else:
            with (output / f"{category}.csv").open("x", encoding="utf-8", newline="") as stream:
                csv.writer(stream).writerow(["run_id", "purpose", "video_file", "status", "error"])
    summary = dict(run_id=run_id, purpose=purpose, statuses=dict(Counter(result["status"] for result in outcomes)),
                   free_disk_bytes_before=free, official_splits_preserved=True, manifest=str(manifest),
                   semantic_approval="NOT IMPLIED BY REVIEW PREVIEW" if purpose == "review_clips" else "validated before acquisition")
    with (output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2))
    return outcomes, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--review-previews", action="store_true")
    mode.add_argument("--download-approved", action="store_true")
    parser.add_argument("--download", action="store_true", help="Explicit network/acquisition action; otherwise dry-run.")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--retries", type=int, choices=range(0, 3), default=1)
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()
    try:
        if not 1 <= args.limit <= 50 or not 1 <= args.timeout <= 120:
            raise ValueError("Limit must be 1..50 and timeout 1..120 seconds.")
        if args.download and not (args.review_previews or args.download_approved):
            raise ValueError("Choose review-previews or download-approved explicitly.")
        rows, access, snapshot = source_context(SELECTION)
        expected = package_rows(rows, access, snapshot, DATA)
        package_path = REVIEW / "semantic_review_package.csv"
        review = create_package(package_path, expected)
        if args.download_approved:
            targets, purpose = approved_targets(rows, review, expected), "approved_videos"
        else:
            targets, purpose = [row for _, row in preview_candidates(rows)], "review_clips"
        # Limit unreviewed acquisition to one training clip for each of the 11 candidates.
        print(f"Package: {package_path}; selection={len(targets)}; max new attempts={args.limit}; purpose={purpose}")
        if args.download:
            acquire(targets, access, DATA, purpose, package_path, args.retries, args.timeout, args.limit)
        else:
            for row in targets[:args.limit]:
                print(f"DRY RUN {row['gloss']} {row['video_file']} [{row['split']}, {row['signer_id']}]")
        pending = [row["citizen_gloss"] for row in review if row["human_decision"] in ("", "NEEDS_REVIEW")]
        print("BULK BLOCKED pending human review: " + ", ".join(pending) if pending else "Review decisions resolved; explicit approved download mode still required.")
        return 0
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
