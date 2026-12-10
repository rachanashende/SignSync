"""Offline, metadata-only 40-concept proposal; no acquisition or model actions.

Generate a NEW version: python -B scripts/plan_asl_citizen_vocabulary.py
Verify read-only: python -B scripts/plan_asl_citizen_vocabulary.py --verify <version directory>
Communication values are declared planning judgments, not measured usefulness.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys
from uuid import uuid4

import acquire_asl_citizen as acquisition


ROOT = Path(__file__).resolve().parents[1]
MINIMUM = dict(train_videos=10, train_signers=10, val_videos=3, val_signers=2, test_videos=8, test_signers=8)
# Explicit name correspondences only; no prefix/fuzzy matching or semantic approval.
ADDITIONS = [
    ("hello", "HELLO", 5), ("thank-you", "THANKYOU", 5), ("please", "PLEASE", 5),
    ("sorry", "SORRY", 5), ("no", "NO", 5), ("where", "WHERE", 5),
    ("when", "WHEN", 4), ("why", "WHY", 4), ("name", "NAME", 5),
    ("me", "ME", 5), ("you", "YOU", 5), ("need", "NEED", 5),
    ("like", "LIKE", 4), ("know", "KNOW", 4), ("understand", "UNDERSTAND", 5),
    ("good", "GOOD", 4), ("bad", "BAD", 4), ("water", "WATER", 5),
    ("work", "WORK", 4), ("school", "SCHOOL", 4), ("home", "HOME", 4),
    ("friend", "FRIEND", 4), ("family", "FAMILY", 4), ("today", "TODAY", 4),
    ("tomorrow", "TOMORROW", 4), ("stop", "STOP", 5), ("wait", "WAIT", 5),
    ("start", "START", 4), ("time", "TIME", 4), ("again", "AGAIN", 5),
]
AMBIGUITY = {
    "DRINK1": "Distinct numbered variant; no choice/merge with DRINK2 approved",
    "DRINK2": "Distinct numbered variant; no choice/merge with DRINK1 approved",
    "THANKYOU": "Explicit spelling correspondence THANK-YOU -> THANKYOU; semantics unverified",
    "BOOK": "Review intended sense/variant; English name alone is insufficient",
    "BEFORE": "Review intended temporal/spatial sense; no definition inferred",
    "GO": "Review directionality/context/variant; no definition inferred",
    "HELP": "Review directionality/context/variant; no definition inferred",
    "WHO": "Review question form/context and nonmanual cues",
    "ME": "Review deictic reference, orientation and context",
    "YOU": "Review deictic reference, orientation and context",
    "LIKE": "Review intended sense; English name can be polysemous",
}
DEFERRED_SUGGESTIONS = {
    "WHAT": ["WHAT1", "WHAT2", "W.H.A.T"], "HOW": ["HOW1", "HOW2"],
    "WANT": ["WANT1", "WANT2"], "EAT": ["EAT1", "EAT2"], "FOOD": [],
}


def catalog(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["gloss"]].append(row)
    return dict(grouped)


def statistics(rows):
    result = {}
    sets = {}
    for split in acquisition.metadata.SPLITS:
        selected = [row for row in rows if row["split"] == split]
        sets[split] = {row["signer_id"] for row in selected}
        result[f"{split}_videos"] = len(selected)
        result[f"{split}_signers"] = len(sets[split])
    result["signer_disjoint"] = not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    return result


def eligibility(stats):
    failures = [f"{key}={stats[key]} < {value}" for key, value in MINIMUM.items() if stats[key] < value]
    if not stats["signer_disjoint"]:
        failures.append("signer overlap")
    return "DEFERRED_INSUFFICIENT_DATA" if failures else "DATA_ELIGIBLE_NOT_SEMANTICALLY_APPROVED", "; ".join(failures)


def propose(rows, access, snapshot, original):
    grouped = catalog(rows)
    specifications = [(row["requested_word"], row["citizen_gloss"], 5 if row["requested_word"] in ("help", "yes", "who", "drink") else 4, "existing")
                      for row in original]
    specifications += [(concept, gloss, value, "new") for concept, gloss, value in ADDITIONS]
    if len({concept for concept, _, _, _ in specifications}) != 40:
        raise ValueError("Expected exactly 40 declared concepts; no silent substitutions.")
    old = {row["citizen_gloss"]: row for row in original}
    result = []
    for concept, gloss, value, origin in specifications:
        if gloss not in grouped:
            raise ValueError(f"Declared exact gloss missing: {gloss}; revise the proposal explicitly, do not substitute.")
        matches = grouped[gloss]
        codes = sorted({row["asl_lex_code"] for row in matches})
        if len(codes) != 1:
            raise ValueError(f"Ambiguous ASL-LEX identity for {gloss}: {codes}")
        stats = statistics(matches)
        status, failure = eligibility(stats)
        info = [access["video_sizes"][row["video_file"]] for row in matches]
        if any(Path(member["member"]).name != row["video_file"] for member, row in zip(info, matches)):
            raise ValueError("ZIP member / metadata filename mismatch")
        previous = old.get(gloss, {})
        ambiguity = AMBIGUITY.get(gloss, "Full sign meaning/variant still requires human review")
        explicit_variant = gloss in ("DRINK1", "DRINK2")
        name_family = sorted(name for name in grouped if re.fullmatch(re.escape(gloss) + r"\d+", name))
        if name_family:
            ambiguity += "; numbered name-family entries also exist: " + ",".join(name_family)
        score = value * 20 + min(stats["train_videos"], 20) + 2 * min(stats["train_signers"], 20) + min(stats["val_signers"], 5) + min(stats["test_signers"], 12) - (10 if gloss in AMBIGUITY or name_family else 0)
        example = min((row for row in matches if row["split"] == "train"), key=lambda row: row["video_file"])
        result.append(dict(concept=concept, citizen_gloss=gloss, asl_lex_code=codes[0], candidate_origin=origin,
            **stats, data_eligibility=status, deferral_reason=failure, communication_value=value,
            priority_score=score, priority_rank=0, variant_disambiguation_required=explicit_variant or bool(name_family),
            ambiguity_notes=ambiguity, existing_approval_status=previous.get("human_decision", "NEEDS_REVIEW"),
            existing_reviewer=previous.get("reviewer", ""), existing_notes=previous.get("notes", ""),
            metadata_snapshot_sha256=snapshot, archive_etag=access["etag"],
            compressed_video_bytes=sum(member["compressed_bytes"] for member in info),
            expanded_video_bytes=sum(member["bytes"] for member in info),
            existing_preview_path=previous.get("preview_path", ""),
            reference_train_file=example["video_file"], reference_archive_member=access["video_sizes"][example["video_file"]]["member"],
            reference_status="EXISTING_REVIEW_PREVIEW" if previous.get("preview_path") else "METADATA_ONLY_NOT_DOWNLOADED",
            user_observation="User reports C-shaped cup-to-mouth DRINK1; NOT expert approval" if gloss == "DRINK1" else ""))
    result.sort(key=lambda row: (-row["priority_score"], row["concept"], row["citizen_gloss"]))
    for rank, row in enumerate(result, 1):
        row["priority_rank"] = rank
    return result


def make_review(proposal):
    result = []
    for row in proposal:
        documented = row["existing_approval_status"] in ("APPROVED", "REJECTED") and row["existing_reviewer"].strip() and row["existing_notes"].strip()
        result.append(dict(row, human_decision=row["existing_approval_status"] if documented else "NEEDS_REVIEW",
                           reviewer=row["existing_reviewer"] if documented else "", notes=row["existing_notes"] if documented else ""))
    return result


def validate_proposal(proposal, rows, access, snapshot, original):
    expected = propose(rows, access, snapshot, original)
    normalized = lambda data: [{key: str(value) for key, value in row.items()} for row in data]
    if normalized(proposal) != normalized(expected):
        raise ValueError("Proposal differs from pinned exact IDs/counts/signers/selection/provenance.")
    if len({row["citizen_gloss"] for row in proposal}) != len(proposal):
        raise ValueError("Duplicate Citizen gloss IDs.")


def validate_review(review, proposal, require_approval=False):
    if len(review) != len(proposal) or len({row.get("citizen_gloss") for row in review}) != len(review):
        raise ValueError("Incomplete or duplicate expanded review rows.")
    by_gloss = {row["citizen_gloss"]: row for row in proposal}
    for row in review:
        expected = by_gloss.get(row.get("citizen_gloss"))
        if expected is None or set(row) != set(expected) | {"human_decision", "reviewer", "notes"}:
            raise ValueError("Unknown candidate or changed expanded review schema.")
        if any(str(row[key]) != str(value) for key, value in expected.items()):
            raise ValueError("Changed immutable expanded review metadata.")
        decision = row["human_decision"]
        if decision not in acquisition.DECISIONS:
            raise ValueError("Invalid human decision.")
        if decision in ("APPROVED", "REJECTED") and (not row["reviewer"].strip() or not row["notes"].strip()):
            raise ValueError("Final decisions require documented reviewer/evidence notes.")
    if require_approval:
        if any(row["human_decision"] in ("", "NEEDS_REVIEW") for row in review):
            raise ValueError("ACQUISITION BLOCKED: unresolved expanded semantic mappings.")
        for concept in {row["concept"] for row in proposal}:
            chosen = [row for row in review if row["concept"] == concept and row["human_decision"] == "APPROVED"]
            if len(chosen) != 1 or chosen[0]["data_eligibility"] != "DATA_ELIGIBLE_NOT_SEMANTICALLY_APPROVED":
                raise ValueError(f"Exactly one data-eligible, human-approved candidate required for {concept}; no variant merging.")


def summarize(proposal, rows, access):
    names = {row["citizen_gloss"] for row in proposal}
    selected = [row for row in rows if row["gloss"] in names]
    eligible = {row["citizen_gloss"] for row in proposal if row["data_eligibility"] == "DATA_ELIGIBLE_NOT_SEMANTICALLY_APPROVED"}
    summary = dict(concepts=len({row["concept"] for row in proposal}), gloss_candidates=len(names),
        **statistics(selected), total_videos=len(selected), distinct_signers=len({row["signer_id"] for row in selected}),
        data_eligible_candidates=len(eligible), deferred_candidates=sorted(names - eligible),
        compressed_video_bytes=sum(access["video_sizes"][row["video_file"]]["compressed_bytes"] for row in selected),
        expanded_video_bytes=sum(access["video_sizes"][row["video_file"]]["bytes"] for row in selected),
        free_disk_bytes=shutil.disk_usage(ROOT).free,
        newly_acquired_videos=0, validation_test_videos_decoded_or_inspected=False)
    summary["conditional_drink_choices_NOT_APPROVAL"] = {}
    for variant in ("DRINK1", "DRINK2"):
        pool = [row for row in selected if row["gloss"] not in ("DRINK1", "DRINK2") or row["gloss"] == variant]
        summary["conditional_drink_choices_NOT_APPROVAL"][variant] = dict(total_videos=len(pool), **statistics(pool),
            compressed_video_bytes=sum(access["video_sizes"][row["video_file"]]["compressed_bytes"] for row in pool))
    return summary


def protected_hashes(root):
    paths = [root / "PRD.md", root / ".gitignore"]
    for name in ("dataset", "models", "scripts", "results"):
        paths.extend(path for path in (root / name).rglob("*") if path.is_file() and "__pycache__" not in path.parts)
    return {path.relative_to(root).as_posix(): acquisition.digest(path) for path in paths if path.exists()}


def check_protected(root, before):
    changed = [name for name, digest in before.items() if not (root / name).is_file() or acquisition.digest(root / name) != digest]
    if changed:
        raise ValueError("Protected inputs changed during planning: " + ", ".join(changed))


def load_inputs():
    rows, access, snapshot = acquisition.source_context(acquisition.SELECTION)
    original = acquisition.read_csv(acquisition.REVIEW / "semantic_review_package.csv")
    expected = acquisition.package_rows(rows, access, snapshot, acquisition.DATA)
    acquisition.validate_package(original, expected)
    if len(original) != 11 or {row["requested_word"] for row in original} != set(acquisition.metadata.WORDS):
        raise ValueError("Original ten concepts / eleven candidate review rows differ from expected snapshot.")
    return rows, access, snapshot, original


def write_bundle(output, proposal, rows, access, summary, protected):
    output.mkdir(parents=True, exist_ok=False)
    review = make_review(proposal)
    acquisition.write_csv(output / "vocabulary_proposal.csv", proposal)
    acquisition.write_csv(output / "expanded_semantic_review.csv", review)
    with (output / "validation_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(summary=summary, minimum_data_rule=MINIMUM, protected_input_hashes=protected,
                       output_initial_review_statuses=dict(Counter(row['human_decision'] for row in review))), stream, indent=2)
    deferred = {concept: [gloss for gloss in glosses if gloss in catalog(rows)] for concept, glosses in DEFERRED_SUGGESTIONS.items()}
    lines = ["# ASL Citizen vocabulary proposal — metadata only / NOT APPROVED", "",
        f"Exactly {summary['concepts']} English planning concepts and {summary['gloss_candidates']} distinct Citizen gloss candidates. The original ten concepts and both DRINK variants remain represented.",
        "All quantities come from pinned official split CSVs and ZIP directory metadata; no video content was decoded, viewed or downloaded in this step. Hash reads are integrity checks only.", "",
        "## Selection and eligibility", "",
        f"Predeclared minimum counts: {MINIMUM}, and zero cross-split signer overlap. Count eligibility is NOT semantic, landmark, boundary or accuracy verification.",
        "Below-threshold candidates are marked DEFERRED_INSUFFICIENT_DATA; no synthetic clips or split moves are permitted. Current deferred list: " + str(summary['deferred_candidates']) + ".",
        "Thirty explicit added name correspondences cover greetings/politeness, questions, pronouns, requests, everyday settings and time/turn management. Communication values 4/5 are declared planning judgments; they are not measurements of ASL usefulness or frequency.",
        "Priority score = 20*communication_value + min(train videos,20) + 2*min(train signers,20) + min(val signers,5) + min(test signers,12) - 10 for an explicitly flagged ambiguity or numbered name family. Sort descending, then concept and exact gloss. Three-split eligibility is a separate gate. Ranking never chooses a DRINK variant or constitutes approval.",
        "The thirty added concepts use verified exact unsuffixed glosses; THANK-YOU -> THANKYOU is an explicit spelling-based correspondence, still semantically unapproved. TIME and AGAIN fill the two slots left after deferring ambiguous suggested concepts. No FOOD -> EAT substitution occurs.",
        f"Suggested concepts deferred outside this proposal: {deferred}. No exact WHAT/HOW/WANT/EAT/FOOD entries were selected. W.H.A.T is not silently equated with WHAT; numeric variants are not collapsed. FOOD has no exact gloss. Other compounds/name neighbors are not replacements.",
        "Unsuffixed labels are not guaranteed unambiguous meanings. Review pronouns/deictic orientation, directionality, senses, variants and nonmanual context. Codes are exact ASL-LEX identifiers, not independent semantic approval.", "",
        "## Proposed candidates", "", "| Rank | Concept | Exact gloss / ASL-LEX | Videos T/V/E | Signers T/V/E | Eligibility |",
        "| ---: | --- | --- | --- | --- | --- |"]
    for row in proposal:
        counts = "/".join(str(row[f"{split}_videos"]) for split in acquisition.metadata.SPLITS)
        signers = "/".join(str(row[f"{split}_signers"]) for split in acquisition.metadata.SPLITS)
        lines.append(f"| {row['priority_rank']} | {row['concept']} | {row['citizen_gloss']} / {row['asl_lex_code']} | {counts} | {signers} | {row['data_eligibility']} |")
    lines += ["", "## Boundaries of this proposal", "",
        "All existing decisions are retained as reference; only a valid documented decision is copied into the new review. The original eleven-row package is untouched. The user's DRINK1 C-shaped cup-to-mouth observation is attributed and does not approve DRINK1, reject DRINK2, or establish expert semantics.",
        "Both DRINK candidates are included in planning totals, NOT merged into a training class. Final forty-class totals must be recalculated after exactly one mapping per concept is approved. No labels.json, model head, feature schema, training data or metric was changed.",
        f"Official global split membership: 40,154/10,304/32,941 videos and 35/6/11 recorded signer IDs, with no overlaps. Proposed-pool totals are {summary['train_videos']}/{summary['val_videos']}/{summary['test_videos']} with {summary['train_signers']}/{summary['val_signers']}/{summary['test_signers']} distinct signer IDs; identities retained, not reassigned.",
        "Small per-class support remains a limitation. No reliability, accuracy, unseen-signer performance or latency improvement is inferred from expanding labels.",
        "Local research/license restrictions remain as documented in dataset_selection/dataset_decision.md; do not redistribute metadata, videos or derived poses. WLASL remains separate. No network or acquisition command is part of this planner.", ""]
    (output / "vocabulary_selection_report.md").write_text("\n".join(lines), encoding="utf-8")
    estimates = ["# Acquisition estimate — planning only, no download authorized", "",
        f"All {summary['gloss_candidates']} candidates: {summary['total_videos']} videos ({summary['train_videos']} train / {summary['val_videos']} val / {summary['test_videos']} test). These include both unapproved DRINK variants.",
        f"ZIP member compressed payload: {summary['compressed_video_bytes']:,} bytes ({summary['compressed_video_bytes']/1024**2:.2f} MiB). Expanded MP4 bytes: {summary['expanded_video_bytes']:,} ({summary['expanded_video_bytes']/1024**2:.2f} MiB). Metadata-only directory size estimates, not validated-video availability/decodability.",
        f"Free disk at planning: {summary['free_disk_bytes']:,} bytes ({summary['free_disk_bytes']/1024**3:.2f} GiB). Exact sizes per candidate are in vocabulary_proposal.csv. No download occurred; disk must be rechecked before future acquisition.",
        "Total above includes already-held review previews; a future resumable download must identify them by original filename/hash/CRC and exact identity before reuse, never move them into an approved cohort merely because they exist. Final bytes depend on mapping decisions, deferrals and quality review.",
        "Symmetric budget scenarios only (neither is selected or approved): " + str(summary["conditional_drink_choices_NOT_APPROVAL"]) + ". Each omits the other DRINK candidate rather than merging variants.",
        "Allow extra transfer for repeated ZIP central directories (~10.7 MB/session), headers, retries and review staging. Current small-batch implementation reopens the central directory per five pending files, so the payload-only number is NOT the total network estimate. Reserve at least 2 GiB working space for RGB pilot plus measured preprocessing needs; no full 42.8 GiB archive acquisition.", "",
        "## Existing downloader compatibility", "",
        "ZIP64 range, ETag, CRC/length, OpenCV decode, atomic no-clobber publication, bounded retries and append-only resume are reusable. However its present CLI CANNOT accept this expanded approved vocabulary as-is.",
        "prepare_asl_citizen_metadata.WORDS is ten concepts; coverage_rows/preview_candidates derive eleven candidates; validate_package requires that exact old schema/set; review mode is capped at eleven; CLI loads the old review path. approved_targets selects only that verified old set. The new expanded CSV has a different schema and is rejected, including in dry-run. No downloader was changed.",
        "Required future change: parameterize vocabulary/review manifest and pinned source hash, validate exact concept/gloss/ASL-LEX IDs and complete forty-concept approvals, keep one explicitly approved candidate per concept, generalize review selection limits, and store a separate vocabulary-version acquisition manifest. Preserve existing ten-word mode/paths and all original splits/signers; never simply replace the global WORDS constant.",
        "Until the expanded semantic review is resolved and that adapter is implemented/tested, bulk acquisition is BLOCKED. The metadata-only approval validator also rejects pending, blank, ambiguous or below-data-threshold choices. No network credentials or packages are required for this plan.", ""]
    (output / "acquisition_estimate.md").write_text("\n".join(estimates), encoding="utf-8")
    guide = ["# Human review of the expanded vocabulary", "",
        f"Edit ONLY human_decision, reviewer and notes in `{(output/'expanded_semantic_review.csv').resolve()}`. All other columns are immutable metadata/provenance. The old eleven-row semantic_review_package.csv is reference-only and was not edited.",
        "Allowed decisions: APPROVED / REJECTED / NEEDS_REVIEW. Blank is not approval. Final decisions require reviewer identity/initials and notes citing meaning/variant evidence. Every concept must have exactly one approved candidate; DRINK1 and DRINK2 remain separate and require explicit resolution, not a merge. If neither fits, retain the block and propose a separately reviewed vocabulary revision.",
        "Counts passing the minimum-data rule do NOT approve signs. No sign definitions are supplied by the official split CSVs and none were invented. ASL-LEX codes, exact original glosses, official ZIP member names and metadata fingerprints identify the source. The reference filename for new signs is TRAIN metadata only; its video was NOT downloaded. No validation/test content was used for development.",
        "Existing local previews are referenced only for the original eleven candidates. No new preview acquisition is authorized in this milestone. For additional signs, review legitimate definitions/references where available; if insufficient evidence, keep NEEDS_REVIEW until a separately authorized training-only preview package can be acquired. Do not invent a per-video URL from a filename.",
        "The user's DRINK1 observation is not expert approval. Review exact meanings/senses, handshape/movement/orientation, directional/deictic context and variants with an ASL-competent reviewer. No unchanged English label alone establishes equivalence to a WLASL sign.",
        "THANK-YOU's recorded Citizen label is THANKYOU. WHAT/HOW/WANT/EAT were deferred because of exact-name/variant ambiguity; FOOD is absent as an exact entry. TIME and AGAIN are separate new concepts, not substitutes claimed equivalent to any deferred concept.",
        "This expanded review is NOT accepted by the current acquisition CLI. Finishing it does not itself execute acquisition; the documented vocabulary-manifest adapter and a separate explicit acquisition instruction are still required.", "",
        "Offline verification command (writes nothing):", "", "```powershell",
        f'.\\.venv\\Scripts\\python.exe -B scripts/plan_asl_citizen_vocabulary.py --verify "{output}"', "```", ""]
    (output / "human_review_guide.md").write_text("\n".join(guide), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    try:
        before = protected_hashes(ROOT)
        rows, access, snapshot, original = load_inputs()
        proposal = propose(rows, access, snapshot, original)
        if args.verify:
            saved = acquisition.read_csv(args.verify / "vocabulary_proposal.csv")
            validate_proposal(saved, rows, access, snapshot, original)
            validate_review(acquisition.read_csv(args.verify / "expanded_semantic_review.csv"), saved)
            print("PASS: exact concepts/glosses/ASL-LEX/counts/splits/signers/provenance; no acquisition.")
        else:
            summary = summarize(proposal, rows, access)
            output = ROOT / "results/evaluation/asl_citizen_vocabulary" / ("vocab40_v1_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8])
            write_bundle(output, proposal, rows, access, summary, before)
            print(json.dumps(summary, indent=2))
            print(f"Version directory: {output}")
        check_protected(ROOT, before)
        print(f"Protected existing files unchanged: {len(before)}")
        return 0
    except (OSError, ValueError, KeyError, AssertionError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
