"""Score atr_track and atr_replay runs, one by one or as a sweep."""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from aerialtrack.latency import read_latency, summarize_latency
from aerialtrack.metrics import accumulate, summarize
from aerialtrack.mot import read_mot
from aerialtrack.replay import gaps_from_frames, identity_recovery
from aerialtrack.visdrone import read_visdrone_gt


def evaluate_run(seq_dir: Path, run_dir: Path, deadline_ms: float = 0) -> dict:
    """Accuracy, latency and identity recovery of one run directory.

    ``deadline_ms`` judges a run that had no budget of its own.
    """
    gt = read_visdrone_gt(seq_dir)
    latency = read_latency(run_dir / "latency.jsonl")
    settings = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    frames = latency["frame"].tolist()
    acc, n_gt, n_pred = accumulate(gt, read_mot(run_dir / "track.txt"), frames)
    result = summarize(acc, seq_dir.name, len(frames), n_gt, n_pred).as_dict()
    result["latency"] = summarize_latency(latency, settings["budget_ms"] or deadline_ms)
    result["recovery"] = identity_recovery(acc.mot_events.reset_index(), gaps_from_frames(frames)).as_dict()
    result["settings"] = settings
    return result


@dataclass(frozen=True)
class Setting:
    """One line of a results table: a tracker and the options it runs with."""

    tracker: str
    options: dict[str, float | str] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)  # columns that name the row
    deadline_ms: float = 0  # for judging runs without a budget

    @property
    def label(self) -> str:
        tags = [v.replace(" ", "-") for v in self.tags.values()]
        return "_".join([self.tracker, *tags, *(f"{k}{text(v)}" for k, v in self.options.items())])


def text(value: float | str) -> str:
    return value if isinstance(value, str) else f"{value:g}"


def budget_settings(budgets: Sequence[float]) -> list[Setting]:
    """Both trackers without a budget, then every way to keep each budget.

    ``bytetrack`` under a budget shows its last answer until the detector is
    done. ``skip`` runs the detector only when it fits. ``rewind`` runs it beside
    the frame loop and applies late results at the frame they belong to.
    """
    out = [Setting("bytetrack"), Setting("budgeted")]
    for b in budgets:
        out.append(Setting("bytetrack", {"budget-ms": b}))
        out += [Setting("budgeted", {"budget-ms": b, "late-results": m}) for m in ("skip", "rewind")]
    return out


def failure_settings(
    drop_rates: Sequence[float], bursts: Sequence[int], jitters: Sequence[float], seeds: Sequence[int]
) -> list[Setting]:
    """Both trackers without a budget under every combination of faults."""
    out = []
    for tracker in ("bytetrack", "budgeted"):
        out.append(Setting(tracker))
        for seed in seeds:
            out += [
                Setting(tracker, {"drop-rate": d, "burst-len": b, "seed": seed})
                for d in drop_rates
                for b in bursts
            ]
            out += [Setting(tracker, {"jitter-ms": j, "seed": seed}) for j in jitters]
    return out


def load_settings(rates: Sequence[float], budget_ms: float) -> list[Setting]:
    """Frames arriving at each rate: the baseline as published, then both trackers with a deadline."""
    out = []
    for fps in rates:
        out.append(Setting("bytetrack", {"fps": fps}, deadline_ms=budget_ms))
        out += [Setting(t, {"fps": fps, "budget-ms": budget_ms}) for t in ("bytetrack", "budgeted")]
    return out


CONDITIONS: dict[str, dict[str, float | str]] = {
    "every frame": {},
    "dropped frames": {"drop-rate": 0.3, "burst-len": 8},
    "jitter": {"jitter-ms": 10},
    "late detections": {"detect-ms": 50, "budget-ms": 16},
}
# What each part of the design is replaced by when it is taken out.
PARTS: dict[str, dict[str, float | str]] = {
    "nothing": {},
    "real time step": {"real-time-step": 0},
    "gaps are not misses": {"age-through-gaps": 1},
    "growing boxes after a gap": {"uncertainty-margin": 0},
    "colour": {"appearance-weight": 0},
    "following the camera": {"camera-motion": 0},
}
LATE_PARTS: dict[str, dict[str, float | str]] = {
    "late results at their own frame": {"late-results": "current"},
    "detector beside the loop": {"late-results": "skip"},
}


def ablation_settings(seeds: Sequence[int]) -> list[Setting]:
    """The budgeted tracker with one part taken out at a time, under each condition."""
    out = []
    for condition, faults in CONDITIONS.items():
        late = condition == "late detections"
        # One step per call has no meaning when several frames share a detection.
        parts = {k: v for k, v in PARTS.items() if not (late and k == "real time step")}
        for part, options in {**parts, **(LATE_PARTS if late else {})}.items():
            for seed in seeds if condition in ("dropped frames", "jitter") else seeds[:1]:
                tags = {"condition": condition, "without": part}
                out.append(Setting("budgeted", {**faults, **options, "seed": seed}, tags))
    return out


def flat_row(setting: Setting, r: dict) -> dict:
    keys = ("sequence", "frames", "gt_boxes", "pred_boxes", "id_true_positives", "false_positives", "misses")
    lat = r["latency"]
    rec = r["recovery"]
    return {
        "tracker": setting.tracker,
        **setting.tags,
        **{k.replace("-", "_"): v for k, v in setting.options.items()},
        **{k: r[k] for k in keys},
        "id_switches": r["id_switches"],
        "mota": r["mota"],
        "idf1": r["idf1"],
        "latency_p50_ms": lat["latency_p50_ms"],
        "latency_p95_ms": lat["latency_p95_ms"],
        "latency_p99_ms": lat["latency_p99_ms"],
        "camera_p50_ms": lat["camera_p50_ms"],
        "tracker_p50_ms": lat["tracker_p50_ms"],
        "tracker_p95_ms": lat["tracker_p95_ms"],
        "shed": lat["shed"],
        "answered_on_time": round(lat["on_time"] * r["frames"]) if lat["on_time"] >= 0 else 0,
        "deadline_missed": lat["deadline_missed"],
        "detector_runs": lat["detector_runs"],
        "tracks_before_gaps": rec["tracks_before_gaps"],
        "recovered_same_id": rec["recovered_same_id"],
        "recovered_new_id": rec["recovered_new_id"],
    }


def pool(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Add up the counts over sequences and recompute the ratios from them."""
    counts = [
        "frames", "gt_boxes", "pred_boxes", "id_true_positives", "false_positives", "misses", "id_switches",
        "shed", "answered_on_time", "deadline_missed",
        "detector_runs", "tracks_before_gaps", "recovered_same_id", "recovered_new_id",
    ]  # fmt: skip
    out = rows.groupby(by, dropna=False, sort=False)[counts].sum()
    errors = out["false_positives"] + out["misses"] + out["id_switches"]
    out["mota"] = 1 - errors / out["gt_boxes"]
    out["idf1"] = 2 * out["id_true_positives"] / (out["gt_boxes"] + out["pred_boxes"])
    # Percentiles do not pool; report the worst sequence.
    for c in ("latency_p95_ms", "latency_p99_ms", "tracker_p95_ms"):
        out[f"worst_{c}"] = rows.groupby(by, dropna=False, sort=False)[c].max()
    out["on_time"] = out["answered_on_time"] / out["frames"]
    kept = out["recovered_same_id"] / out["tracks_before_gaps"].where(out["tracks_before_gaps"] > 0, math.nan)
    out["identity_kept"] = kept
    return out.reset_index()


def _run_one(args: list[str], seq: Path, out: Path, setting: Setting) -> dict:
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
    return flat_row(setting, evaluate_run(seq, out, setting.deadline_ms))


def run_sweep(
    command: Sequence[str],
    sequences: Sequence[Path],
    settings: Sequence[Setting],
    raw: Path,
    per_sequence: dict[str, list[str]],
    workers: int = 1,
) -> pd.DataFrame:
    """Run ``command`` for every sequence and setting, then score each run.

    ``per_sequence`` maps a sequence name to extra arguments, such as its
    recording. Live runs need ``workers=1`` so they do not disturb each other's
    timings; replays take time from the recording and may run side by side.
    """
    jobs = []
    for seq in sequences:
        for s in settings:
            out = raw / seq.name / s.label
            args = [*command, "--seq", str(seq), "--out", str(out), "--tracker", s.tracker]
            args += per_sequence.get(seq.name, [])
            for k, v in s.options.items():
                args += [f"--{k}", text(v)]
            jobs.append((args, seq, out, s))
    rows = []
    with ProcessPoolExecutor(workers) as pool_:
        for (_, seq, _, s), r in zip(jobs, pool_.map(_run_one, *zip(*jobs, strict=True)), strict=True):
            rows.append(r)
            print(f"{seq.name} {s.label}: MOTA {r['mota']:.3f} IDF1 {r['idf1']:.3f}", flush=True)
    return pd.DataFrame(rows)
