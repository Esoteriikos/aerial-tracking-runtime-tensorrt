"""Command line for scoring runs.

aerialtrack evaluate  score one atr_track or atr_replay output directory
aerialtrack budgets   accuracy and latency against the per-frame budget
aerialtrack failures  accuracy and identity recovery under drops and jitter
aerialtrack ablations the budgeted tracker with one part taken out at a time
aerialtrack load      frames arriving faster than they can be answered
aerialtrack stereo    camera poses on KITTI under dropped, late and dark images
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import pandas as pd

from aerialtrack.pose import pool_poses, stereo_sweep
from aerialtrack.runs import (
    ablation_settings,
    budget_settings,
    evaluate_run,
    failure_settings,
    load_settings,
    pool,
    run_sweep,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "visdrone-mot-val"


def _output(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def provenance() -> dict:
    """What a result needs to be repeated: command, commit, hardware."""
    gpu = _output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    return {
        "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
        "commit": _output(["git", "rev-parse", "--short", "HEAD"]),
        "gpu": gpu,
        "machine": platform.platform(),
        "processor": platform.processor(),
    }


def _floats(text: str) -> list[float]:
    return [float(v) for v in text.split(",") if v]


def _ints(text: str) -> list[int]:
    return [int(v) for v in text.split(",") if v]


def _sequences(names: list[str], data: Path) -> list[Path]:
    seqs = [data / n for n in names] if names else sorted(p.parent.parent for p in data.glob("*/gt/gt.txt"))
    missing = [s.name for s in seqs if not (s / "gt" / "gt.txt").exists()]
    if missing or not seqs:
        sys.exit(f"no ground truth for {missing or data}; run scripts/download_data.py")
    return seqs


def cmd_evaluate(a: argparse.Namespace) -> None:
    r = evaluate_run(Path(a.seq), Path(a.run))
    lat, rec = r["latency"], r["recovery"]
    print(
        f"{r['sequence']}: MOTA {r['mota']:.3f}  IDF1 {r['idf1']:.3f}  identity switches {r['id_switches']}"
    )
    print(
        f"p95 latency {lat['latency_p95_ms']:.1f} ms, detector ran on {lat['detector_runs']} of "
        f"{lat['frames']} frames, {lat['deadline_missed']} deadlines missed"
    )
    if rec["gaps"]:
        print(
            f"{rec['gaps']} gaps: {rec['recovered_same_id']} of {rec['tracks_before_gaps']} tracks "
            f"kept their identity, {rec['recovered_new_id']} got a new one, {rec['not_recovered']} were lost"
        )
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(
            json.dumps({**r, "provenance": provenance()}, indent=2) + "\n", encoding="utf-8"
        )


def _sweep(
    a: argparse.Namespace, name: str, settings: list, by: list[str], real_time: tuple[str, ...] = ()
) -> None:
    seqs = _sequences(a.sequence, Path(a.data))
    per_seq = {}
    if a.recordings:
        per_seq = {s.name: ["--detections", str(Path(a.recordings) / f"{s.name}.jsonl")] for s in seqs}
        command = [str(Path(a.build) / "atr_replay")]
        if a.detect_ms is not None:
            command += ["--detect-ms", f"{a.detect_ms:g}"]
    else:
        command = [str(Path(a.build) / "atr_track"), "--model", a.model, "--backend", a.backend]
    command += real_time
    out = Path(a.out)
    name += a.suffix
    # Side by side only when no run measures time.
    workers = max(1, (os.cpu_count() or 2) // 2) if a.recordings and not real_time else 1
    rows = run_sweep(command, seqs, settings, out / "raw" / name, per_seq, workers)
    total = pool(rows, by)
    rows.to_csv(out / f"{name}_by_sequence.csv", index=False, float_format="%.4f")
    total.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
    meta = {**provenance(), "sequences": [s.name for s in seqs]}
    (out / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    shown = [*by, "mota", "idf1", "id_switches", "identity_kept", "worst_latency_p95_ms", "detector_runs"]
    if real_time:
        shown += ["on_time", "shed", "worst_latency_p99_ms", "worst_tracker_p95_ms"]
    print("\n" + total[shown].to_string(index=False, float_format="%.3f"))


def cmd_budgets(a: argparse.Namespace) -> None:
    if not a.model and not a.recordings:
        sys.exit("give --model for live runs or --recordings for recorded detections")
    _sweep(a, "budgets", budget_settings(_floats(a.budgets)), ["tracker", "budget_ms", "late_results"])


def cmd_failures(a: argparse.Namespace) -> None:
    settings = failure_settings(_floats(a.drop_rates), _ints(a.bursts), _floats(a.jitters), _ints(a.seeds))
    _sweep(a, "failures", settings, ["tracker", "drop_rate", "burst_len", "jitter_ms"])


def cmd_ablations(a: argparse.Namespace) -> None:
    _sweep(a, "ablations", ablation_settings(_ints(a.seeds)), ["tracker", "condition", "without"])


def cmd_load(a: argparse.Namespace) -> None:
    if not a.model and not a.recordings:
        sys.exit("give --model for live runs or --recordings for recorded detections")
    # Images are decoded beforehand: no decoder keeps up with these rates.
    real_time = ("--clock", "wall") if a.recordings else ("--preload", "1")
    real_time += ("--max-frames", str(a.max_frames))
    _sweep(
        a, "load", load_settings(_floats(a.rates), a.budget_ms), ["tracker", "fps", "budget_ms"], real_time
    )


def cmd_stereo(a: argparse.Namespace) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.pool:
        parts = sorted(Path(a.pool).glob("stereo_by_run_*.csv"))
        rows = pd.concat([pd.read_csv(p, dtype={"sequence": str}) for p in parts], ignore_index=True)
        name = "stereo"
    else:
        data = Path(a.data)
        seqs = [data / n for n in a.sequence] or sorted(p.parent for p in data.glob("*/poses.txt"))
        if not seqs or any(not (s / "poses.txt").exists() for s in seqs):
            sys.exit(f"no KITTI sequences in {data}; run scripts/download_kitti.py")
        workers = max(1, (os.cpu_count() or 2) // 2)
        binary = str(Path(a.build) / "atr_stereo")
        rows = stereo_sweep(binary, seqs, out / "raw" / "stereo", a.rate, a.burst, _ints(a.seeds), workers)
        name = "stereo" + a.suffix
    total = pool_poses(rows, ["fault", "odometry"])
    rows.to_csv(out / f"{name.replace('stereo', 'stereo_by_run', 1)}.csv", index=False, float_format="%.4f")
    total.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
    meta = {**provenance(), "sequences": sorted(set(rows["sequence"]))}
    (out / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(total.to_string(index=False, float_format="%.3f"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="aerialtrack", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(required=True)
    e = sub.add_parser("evaluate", help="score one run")
    e.add_argument("--seq", required=True, help="sequence directory with gt/gt.txt")
    e.add_argument("--run", required=True, help="output directory of atr_track or atr_replay")
    e.add_argument("--out", help="also write the scores as JSON")
    e.set_defaults(func=cmd_evaluate)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--build", default="build", help="directory with the binaries")
    common.add_argument("--data", default=str(DATA), help="directory with the sequences")
    common.add_argument("--sequence", action="append", default=[], help="sequence name; default all present")
    common.add_argument("--model", help="detector for live runs")
    common.add_argument("--backend", default="tensorrt", choices=["tensorrt", "onnxruntime"])
    common.add_argument("--recordings", help="directory with <sequence>.jsonl from atr_track --record")
    common.add_argument("--detect-ms", type=float, help="with --recordings: use this detector time instead")
    common.add_argument("--out", default="results")
    common.add_argument("--suffix", default="", help="added to the names of the result files")

    b = sub.add_parser("budgets", parents=[common], help="sweep the per-frame budget")
    b.add_argument("--budgets", default="33,16,8", help="ms per frame")
    b.set_defaults(func=cmd_budgets)

    f = sub.add_parser("failures", parents=[common], help="inject frame drops and timestamp jitter")
    f.add_argument("--drop-rates", default="0.1,0.3")
    f.add_argument("--bursts", default="1,5,15")
    f.add_argument("--jitters", default="5,15")
    f.add_argument("--seeds", default="1,2,3")
    f.set_defaults(func=cmd_failures)

    ld = sub.add_parser("load", parents=[common], help="raise the arrival rate until frames are given up")
    ld.add_argument("--rates", default="30,60,120,240,480", help="frames per second")
    ld.add_argument("--budget-ms", type=float, default=16)
    ld.add_argument("--max-frames", type=int, default=180, help="per sequence; all are held in memory")
    ld.set_defaults(func=cmd_load)

    t = sub.add_parser("ablations", parents=[common], help="take out one part of the tracker at a time")
    t.add_argument("--seeds", default="1,2,3")
    t.set_defaults(func=cmd_ablations)

    st = sub.add_parser("stereo", help="camera poses on KITTI, with and without faults")
    st.add_argument("--build", default="build", help="directory with the binaries")
    st.add_argument("--data", default=str(ROOT / "data" / "kitti"))
    st.add_argument("--sequence", action="append", default=[], help="such as 04; default all present")
    st.add_argument("--out", default="results")
    st.add_argument("--rate", type=float, default=0.15, help="share of frames with the fault")
    st.add_argument("--burst", type=int, default=3, help="frames each fault lasts")
    st.add_argument("--seeds", default="1,2,3")
    st.add_argument("--suffix", default="", help="added to the names of the result files")
    st.add_argument("--pool", help="only combine the stereo_by_run_*.csv files in this directory")
    st.set_defaults(func=cmd_stereo)
    a = ap.parse_args(argv)
    if a.func in (cmd_failures, cmd_ablations) and not a.recordings:
        ap.error("this sweep replays recorded detections: give --recordings")
    a.func(a)


if __name__ == "__main__":
    main()
