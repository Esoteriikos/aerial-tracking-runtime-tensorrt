import json

import pandas as pd

from aerialtrack.latency import read_latency, summarize_latency
from aerialtrack.replay import gaps_from_frames, identity_recovery


def test_latency_percentiles_and_reasons(tmp_path):
    rows = []
    for i in range(1, 101):
        ran = i % 4 == 1
        rows.append(
            {
                "frame": i,
                "detector_ran": ran,
                "reason": "fits" if ran else "estimate_exceeds_slack",
                "detect_ms": 80.0 if ran else 0.0,
                "total_ms": 85.0 if ran else 2.0,
                "latency_ms": 90.0 if ran else 5.0,
            }
        )
    p = tmp_path / "latency.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    df = read_latency(p)
    s = summarize_latency(df, budget_ms=50.0)
    assert s["frames"] == 100
    assert s["detector_runs"] == 25
    assert s["reasons"] == {"estimate_exceeds_slack": 75, "fits": 25}
    assert s["latency_p50_ms"] == 5.0
    assert s["latency_p95_ms"] == 90.0
    assert s["deadline_missed"] == 25


def test_gaps_from_frames():
    assert gaps_from_frames([1, 2, 3, 7, 8, 10]) == [(3, 7), (8, 10)]
    assert gaps_from_frames([2, 3]) == []


def test_identity_recovery_counts_same_and_new_ids():
    ev = pd.DataFrame(
        [
            {"FrameId": 3, "Type": "MATCH", "OId": 1, "HId": 10},
            {"FrameId": 3, "Type": "MATCH", "OId": 2, "HId": 20},
            {"FrameId": 3, "Type": "MATCH", "OId": 3, "HId": 30},
            {"FrameId": 7, "Type": "MATCH", "OId": 1, "HId": 10},
            {"FrameId": 8, "Type": "SWITCH", "OId": 2, "HId": 21},
        ]
    )
    r = identity_recovery(ev, [(3, 7)], window=10)
    assert r.tracks_before_gaps == 3
    assert r.recovered_same_id == 1
    assert r.recovered_new_id == 1
    assert r.not_recovered == 1
    assert r.mean_frames_to_recover == 0.5
