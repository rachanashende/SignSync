"""Threshold sweep for per-take captions (docs/TEST_PLAN.md, threshold protocol).

Reads a CSV with columns:
  take_type         correct | wrong_sign | idle
  true_label        the sign intended (ignored for idle)
  top1_label        model's top-1 class; empty if the model never ran (rejected / no hands)
  confidence        top-1 softmax probability; empty if the model never ran
  hand_frame_share  share of real frames with a hand, 0..1

A take is captioned at threshold t (and hand gate g) when the model ran,
confidence >= t, and hand_frame_share >= g. This mirrors captionFor() in
extension/lib/segment_caption.js; it changes nothing in the extension.

Usage:
  python tools/threshold_report.py takes.csv
  python tools/threshold_report.py takes.csv --min-hand-share 0.5 --min-hand-share 0.7
"""
import argparse
import csv
import sys

TYPES = ("correct", "wrong_sign", "idle")
THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(13)]  # 0.30 .. 0.90


def _float(value):
    value = (value or "").strip()
    return float(value) if value else None


def load(path):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = {"take_type", "true_label", "top1_label", "confidence", "hand_frame_share"} - set(reader.fieldnames or [])
        if missing:
            sys.exit(f"missing columns: {', '.join(sorted(missing))}")
        for n, r in enumerate(reader, start=2):
            kind = (r["take_type"] or "").strip().lower()
            if kind not in TYPES:
                sys.exit(f"line {n}: take_type must be one of {TYPES}, got {r['take_type']!r}")
            rows.append({
                "type": kind,
                "true": (r["true_label"] or "").strip(),
                "top1": (r["top1_label"] or "").strip(),
                "conf": _float(r["confidence"]),
                "share": _float(r["hand_frame_share"]) or 0.0,
            })
    return rows


def sweep(rows, gate=0.0):
    out = []
    for t in THRESHOLDS:
        c = {"t": t, "ok": 0, "unsure": 0, "miscap": 0, "wrong_cap": 0, "idle_cap": 0}
        for r in rows:
            captioned = r["conf"] is not None and r["top1"] and r["conf"] >= t and r["share"] >= gate
            if r["type"] == "correct":
                if not captioned:
                    c["unsure"] += 1
                elif r["top1"] == r["true"]:
                    c["ok"] += 1
                else:
                    c["miscap"] += 1
            elif r["type"] == "wrong_sign":
                c["wrong_cap"] += captioned
            else:
                c["idle_cap"] += captioned
        out.append(c)
    return out


def table(rows, gate):
    n = {k: sum(r["type"] == k for r in rows) for k in TYPES}
    title = "no hand gate" if gate == 0 else f"hand_frame_share >= {gate:.2f}"
    lines = [
        f"== {title} ==  takes: correct={n['correct']} wrong_sign={n['wrong_sign']} idle={n['idle']}",
        f"{'thresh':>6} | {'correct ok':>10} | {'correct unsure':>14} | {'correct mislabeled':>18} | {'wrong-sign captioned':>20} | {'idle captioned':>14}",
    ]
    for c in sweep(rows, gate):
        lines.append(
            f"{c['t']:>6.2f} | {c['ok']:>4}/{n['correct']:<5} | {c['unsure']:>8}/{n['correct']:<5} | "
            f"{c['miscap']:>12}/{n['correct']:<5} | {c['wrong_cap']:>14}/{n['wrong_sign']:<5} | {c['idle_cap']:>8}/{n['idle']:<5}"
        )
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--min-hand-share", type=float, action="append", default=[],
                    help="also print the sweep with this minimum hand_frame_share (repeatable)")
    args = ap.parse_args(argv)
    rows = load(args.csv)
    print(table(rows, 0.0))
    for g in args.min_hand_share:
        print()
        print(table(rows, g))
    print("\nFalse captions = wrong-sign captioned + idle captioned (+ correct mislabeled).")


if __name__ == "__main__":
    main()
