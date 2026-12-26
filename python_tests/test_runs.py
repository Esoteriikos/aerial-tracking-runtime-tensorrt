import json

import pandas as pd
import pytest

from aerialtrack.latency import summarize_latency
from aerialtrack.runs import (
    Setting,
    ablation_settings,
    budget_settings,
    evaluate_run,
    failure_settings,
    flat_row,
    pool,
)


@pytest.fixture
def run(tmp_path):
    """One car for six frames; frame 3 never arrives and the id changes after it."""
    seq, out = tmp_path / "seq", tmp_path / "out"
    (seq / "gt").mkdir(parents=True)
    out.mkdir()
    (seq / "gt" / "gt.txt").write_text("".join(f"{f},1,{10 * f},50,40,30,1,4,0,0\n" for f in range(1, 7)))
    frames = [1, 2, 4, 5, 6]
    (out / "track.txt").write_text(
        "".join(f"{f},{7 if f < 3 else 8},{10 * f},50,40,30,0.9,3,-1,0\n" for f in frames)
    )
    log = [
        {"frame": f, "detector_ran": True, "reason": "fits", "detect_ms": 5, "latency_ms": 6 + f}
        for f in frames
    ]
    (out / "latency.jsonl").write_text("\n".join(json.dumps(x) for x in log))
    (out / "summary.json").write_text(json.dumps({"budget_ms": 10}))
    return seq, out


def test_a_dropped_frame_costs_identity_and_not_recall(run):
    r = evaluate_run(*run)
    assert r["misses"] == 0
    assert r["id_switches"] == 1
    assert r["recovery"]["gaps"] == 1
    assert r["recovery"]["recovered_new_id"] == 1
    assert r["latency"]["deadline_missed"] == 2


def test_pooling_recomputes_ratios_from_counts(run):
    r = evaluate_run(*run)
    row = flat_row(Setting("budgeted", {"budget-ms": 10}), r)
    total = pool(pd.DataFrame([row, {**row, "sequence": "other"}]), ["tracker", "budget_ms"])
    assert len(total) == 1
    assert total.loc[0, "gt_boxes"] == 10
    assert total.loc[0, "mota"] == pytest.approx(r["mota"])
    assert total.loc[0, "idf1"] == pytest.approx(r["idf1"])
    assert total.loc[0, "identity_kept"] == 0


def test_settings_have_unique_labels():
    settings = budget_settings([16]) + failure_settings([0.1], [1, 5], [5], [1, 2])
    labels = [s.label for s in settings]
    assert len(set(labels)) == len(labels) - 2  # both sweeps start from the fault-free, unbudgeted runs
    assert "budgeted_budget-ms16_late-resultsrewind" in labels


def test_each_ablation_changes_one_part():
    settings = ablation_settings([1, 2])
    assert len({s.label for s in settings}) == len(settings)
    full = {s.tags["condition"]: s.options for s in settings if s.tags["without"] == "nothing"}
    for s in settings:
        base = full[s.tags["condition"]]
        changed = {k for k in s.options if k != "seed" and s.options[k] != base.get(k)}
        assert len(changed) == (s.tags["without"] != "nothing")


def test_a_shed_frame_is_neither_fast_nor_on_time():
    log = pd.DataFrame(
        {
            "latency_ms": [5.0, 6.0, 20.0, 0.1],
            "shed": [False, False, False, True],
            "detector_ran": [True, False, False, False],
            "detect_ms": [4.0, 0, 0, 0],
            "reason": ["fits", "fits", "fits", "shed"],
        }
    )
    s = summarize_latency(log, budget_ms=16)
    assert s["shed"] == 1
    assert s["deadline_missed"] == 1
    assert s["on_time"] == 0.5
    assert s["latency_p50_ms"] == 6.0
