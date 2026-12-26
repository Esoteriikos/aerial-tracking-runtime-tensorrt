"""Accuracy of camera poses, by the KITTI odometry measure, and across faults."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LENGTHS = (100, 200, 300, 400, 500, 600, 700, 800)  # metres, as in the benchmark
STEP = 10  # a segment starts at every tenth frame


@dataclass
class PoseErrors:
    frames: int
    segments: int
    translation_percent: float  # drift per distance, mean over all segments
    rotation_deg_per_100m: float
    faults: int
    fault_error_m: float  # mean position error picked up from before a fault to after it
    worst_fault_error_m: float
    predicted: int
    ms_p50: float
    ms_p95: float

    def as_dict(self) -> dict:
        return asdict(self)


def read_poses(path: Path) -> np.ndarray:
    rows = np.loadtxt(path).reshape(-1, 3, 4)
    out = np.tile(np.eye(4), (len(rows), 1, 1))
    out[:, :3] = rows
    return out


def relative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.inv(a) @ b


def angle(t: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(t[:3, :3]) - 1) / 2, -1, 1)))


def segment_errors(truth: np.ndarray, poses: np.ndarray) -> np.ndarray:
    """(translation error per metre, rotation error per metre) of every segment."""
    steps = np.linalg.norm(np.diff(truth[:, :3, 3], axis=0), axis=1)
    travelled = np.concatenate([[0.0], np.cumsum(steps)])
    out = []
    for i in range(0, len(truth), STEP):
        for length in LENGTHS:
            j = int(np.searchsorted(travelled, travelled[i] + length))
            if j >= len(truth):
                break
            error = relative(relative(poses[i], poses[j]), relative(truth[i], truth[j]))
            out.append((np.linalg.norm(error[:3, 3]) / length, angle(error) / length))
    return np.array(out).reshape(-1, 2)


def fault_spans(frames: np.ndarray, faulty: np.ndarray, settle: int = 3) -> list[tuple[int, int]]:
    """Positions (last good delivered frame, ``settle`` good frames later) around each fault.

    A fault is a run of faulty frames, a run of missing ones, or both together.
    """
    spans = []
    i = 0
    n = len(frames)
    while i < n - 1:
        if not faulty[i + 1] and frames[i + 1] == frames[i] + 1:
            i += 1
            continue
        end = i + 1
        while end < n and (faulty[end] or (end + 1 < n and frames[end + 1] != frames[end] + 1)):
            end += 1
        spans.append((i, min(end + settle - 1, n - 1)))
        i = max(end, i + 1)
    return spans


def evaluate_poses(seq: Path, run: Path) -> PoseErrors:
    log = [json.loads(line) for line in (run / "poses.jsonl").read_text(encoding="utf-8").splitlines()]
    frames = np.array([r["frame"] for r in log])
    truth = read_poses(seq / "poses.txt")[frames]
    poses = np.tile(np.eye(4), (len(log), 1, 1))
    poses[:, :3] = np.array([r["pose"] for r in log]).reshape(-1, 3, 4)
    faulty = np.array([r["dark"] or r["right_frame"] != r["frame"] for r in log])
    segments = segment_errors(truth, poses)
    spans = fault_spans(frames, faulty)
    jumps = [
        float(np.linalg.norm(relative(relative(poses[a], poses[b]), relative(truth[a], truth[b]))[:3, 3]))
        for a, b in spans
    ]
    nan = float("nan")
    ms = np.array([r["ms"] for r in log[1:]])
    return PoseErrors(
        frames=len(log),
        segments=len(segments),
        translation_percent=float(100 * segments[:, 0].mean()) if len(segments) else nan,
        rotation_deg_per_100m=float(100 * np.degrees(segments[:, 1].mean())) if len(segments) else nan,
        faults=len(spans),
        fault_error_m=float(np.mean(jumps)) if jumps else nan,
        worst_fault_error_m=float(np.max(jumps)) if jumps else nan,
        predicted=sum(r["source"] == "predicted" for r in log),
        ms_p50=float(np.percentile(ms, 50)),
        ms_p95=float(np.percentile(ms, 95)),
    )


FAULTS = {"none": None, "dropped": "drop-rate", "right image late": "lag-rate", "dark": "dark-rate"}


def _run_one(job: tuple[list[str], Path, Path, dict]) -> dict:
    command, seq, out, tags = job
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    return {**tags, **evaluate_poses(seq, out).as_dict()}


def stereo_sweep(
    binary: str,
    sequences: Sequence[Path],
    raw: Path,
    rate: float,
    burst: int,
    seeds: Sequence[int],
    workers: int,
) -> pd.DataFrame:
    """Plain and bridged odometry, without faults and with each kind."""
    jobs = []
    for seq in sequences:
        for fault, option in FAULTS.items():
            for bridge in (0, 1):
                for seed in seeds if option else seeds[:1]:
                    out = raw / seq.name / f"{fault.replace(' ', '-')}-{bridge}-{seed}"
                    command = [binary, "--seq", str(seq), "--out", str(out), "--bridge", str(bridge)]
                    if option:
                        command += [
                            f"--{option}",
                            f"{rate:g}",
                            "--burst-len",
                            str(burst),
                            "--seed",
                            str(seed),
                        ]
                    odometry = "bridged" if bridge else "frame to frame"
                    tags = {"sequence": seq.name, "fault": fault, "odometry": odometry, "seed": seed}
                    jobs.append((command, seq, out, tags))
    with ProcessPoolExecutor(workers) as executor:
        return pd.DataFrame(executor.map(_run_one, jobs))


def pool_poses(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Means weighted by segments and by faults; the worst fault is the worst of all."""
    out = []
    for key, g in rows.groupby(by, sort=False):
        n, k = g["segments"], g["faults"]
        out.append(
            {
                **dict(zip(by, key, strict=True)),
                "runs": len(g),
                "frames": g["frames"].sum(),
                "translation_percent": (g["translation_percent"] * n).sum() / n.sum(),
                "rotation_deg_per_100m": (g["rotation_deg_per_100m"] * n).sum() / n.sum(),
                "worst_run_translation_percent": g["translation_percent"].max(),
                "faults": k.sum(),
                "fault_error_m": (g["fault_error_m"] * k).sum() / k.sum() if k.sum() else float("nan"),
                "worst_fault_error_m": g["worst_fault_error_m"].max(),
                "predicted": g["predicted"].sum(),
                "ms_p50": g["ms_p50"].median(),
                "worst_ms_p95": g["ms_p95"].max(),
            }
        )
    return pd.DataFrame(out)
