import json

import numpy as np
import pytest

from aerialtrack.pose import evaluate_poses, fault_spans, segment_errors


def straight(n: int, step: float) -> np.ndarray:
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, 2, 3] = np.arange(n) * step
    return poses


def test_one_percent_too_long_is_one_percent_drift():
    errors = segment_errors(straight(400, 1.0), straight(400, 1.01))
    assert len(errors) > 50
    assert errors[:, 0].mean() == pytest.approx(0.01, rel=0.02)
    assert errors[:, 1].max() == pytest.approx(0, abs=1e-6)


def test_fault_spans_cover_missing_and_faulty_frames():
    frames = np.array([0, 1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13])
    faulty = np.isin(frames, [9, 10])
    # Frames 3 and 4 never arrive; 9 and 10 are bad.
    assert fault_spans(frames, faulty) == [(2, 5), (6, 11)]
    assert fault_spans(np.arange(5), np.zeros(5, dtype=bool)) == []


def test_a_jump_during_a_fault_is_reported(tmp_path):
    truth = straight(30, 1.0)
    np.savetxt(tmp_path / "poses.txt", truth[:, :3].reshape(30, 12))
    rows = []
    for i in range(30):
        pose = truth[i].copy()
        if i >= 12:
            pose[0, 3] += 0.5  # half a metre sideways, picked up while it was dark
        rows.append(
            {
                "frame": i,
                "right_frame": i,
                "dark": i in (11, 12),
                "source": "predicted" if i in (11, 12) else "measured",
                "ms": 5.0,
                "pose": pose[:3].reshape(12).tolist(),
            }
        )
    (tmp_path / "poses.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    e = evaluate_poses(tmp_path, tmp_path)
    assert e.faults == 1
    assert e.fault_error_m == pytest.approx(0.5)
    assert e.predicted == 2
