import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import threshold_report as tr

CSV = """take_type,true_label,top1_label,confidence,hand_frame_share,status
correct,hello,hello,0.80,0.9,caption
correct,hello,help,0.75,0.9,caption
correct,yes,yes,0.40,0.9,unsure
wrong_sign,hello,stop,0.85,0.8,caption
idle,none,water,0.60,0.2,caption
idle,none,,,0.0,no-hands
"""


def row_at(rows, t, gate=0.0):
    return next(c for c in tr.sweep(rows, gate) if c["t"] == t)


def test_sweep_counts(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text(CSV)
    rows = tr.load(p)
    assert [c["t"] for c in tr.sweep(rows)][0] == 0.30 and tr.THRESHOLDS[-1] == 0.90
    c = row_at(rows, 0.30)
    assert (c["ok"], c["unsure"], c["miscap"], c["wrong_cap"], c["idle_cap"]) == (2, 0, 1, 1, 1)
    c = row_at(rows, 0.70)
    assert (c["ok"], c["unsure"], c["miscap"], c["wrong_cap"], c["idle_cap"]) == (1, 1, 1, 1, 0)
    c = row_at(rows, 0.30, gate=0.5)
    assert c["idle_cap"] == 0 and c["ok"] == 2
