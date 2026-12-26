"""Compare the C++ ByteTrack with the original Python code on the same detections.

Both run at the published defaults on every frame of each recording. The
original measures boxes in whole pixels (a box from x1 to x2 is x2 - x1 + 1
wide), the C++ version continuously. The third run gives the original
the continuous formula, which separates that difference from any other.

    uv run --group reference scripts/compare_bytetrack.py --recordings recordings
"""

from __future__ import annotations

import argparse
import json
import subprocess
from functools import partial
from pathlib import Path

import pandas as pd

from aerialtrack import reference
from aerialtrack.cli import DATA, ROOT, _sequences, provenance
from aerialtrack.metrics import accumulate, iou_matrix, summarize
from aerialtrack.mot import read_mot
from aerialtrack.visdrone import read_visdrone_gt

CLASSES = {0, 3, 4, 5, 8}  # the default of atr_replay


def agreement(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """Share of boxes in either output that the other has too, with the same partner id throughout."""
    pairs: dict[tuple[int, int], int] = {}
    b_frames = dict(tuple(b.groupby("frame")))
    for frame, x in a.groupby("frame"):
        y = b_frames.get(frame)
        if y is None:
            continue
        iou = iou_matrix(x[["x", "y", "w", "h"]].to_numpy(float), y[["x", "y", "w", "h"]].to_numpy(float))
        for i, j in zip(*(iou > 0.99).nonzero(), strict=True):
            key = (int(x["id"].iloc[i]), int(y["id"].iloc[j]))
            pairs[key] = pairs.get(key, 0) + 1
    used_a: set[int] = set()
    used_b: set[int] = set()
    same = 0
    for (i, j), n in sorted(pairs.items(), key=lambda kv: -kv[1]):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            same += n
    return 2 * same / max(1, len(a) + len(b))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", required=True)
    ap.add_argument("--build", default="build")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--sequence", action="append", default=[])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    raw = out / "raw" / "reference"
    raw.mkdir(parents=True, exist_ok=True)
    rows = []
    for seq in _sequences(args.sequence, Path(args.data)):
        source = Path(args.recordings) / f"{seq.name}.jsonl"
        recording = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
        ours = raw / f"{seq.name}-cpp"
        command = [str(Path(args.build) / "atr_replay"), "--detections", str(source), "--out", str(ours)]
        subprocess.run([*command, "--tracker", "bytetrack"], check=True, stdout=subprocess.DEVNULL)
        outputs = {"this repository, C++": ours / "track.txt"}
        for name, extra in (("original, Python", 1.0), ("original with continuous IoU", 0.0)):
            tracker = reference.load(ROOT / "third_party", partial(reference.pixel_iou, extra=extra))
            path = raw / f"{seq.name}-python{extra:.0f}.txt"
            path.write_text("\n".join(reference.track(tracker, recording, CLASSES)) + "\n", encoding="utf-8")
            outputs[name] = path
        gt = read_visdrone_gt(seq)
        frames = [f["frame"] for f in recording]
        cpp = read_mot(ours / "track.txt")
        for name, path in outputs.items():
            tracks = read_mot(path)
            acc, n_gt, n_pred = accumulate(gt, tracks, frames)
            r = summarize(acc, seq.name, len(frames), n_gt, n_pred).as_dict()
            same = agreement(cpp, tracks)
            rows.append({"implementation": name, "same_as_cpp": same, "boxes": len(tracks), **r})
            print(f"{seq.name} {name}: MOTA {r['mota']:.4f} IDF1 {r['idf1']:.4f} same {same:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "reference_by_sequence.csv", index=False, float_format="%.5f")
    counts = ["gt_boxes", "pred_boxes", "id_true_positives", "false_positives", "misses", "id_switches"]
    df["agreeing"] = df["same_as_cpp"] * df["boxes"]
    total = df.groupby("implementation", sort=False)[[*counts, "agreeing", "boxes"]].sum()
    errors = total["false_positives"] + total["misses"] + total["id_switches"]
    total["mota"] = 1 - errors / total["gt_boxes"]
    total["idf1"] = 2 * total["id_true_positives"] / (total["gt_boxes"] + total["pred_boxes"])
    total["same_as_cpp"] = total["agreeing"] / total["boxes"]
    total = total.drop(columns=["agreeing", "boxes"]).reset_index()
    total.to_csv(out / "reference.csv", index=False, float_format="%.5f")
    meta = {**provenance(), "original_commit": reference.COMMIT}
    (out / "reference.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        "\n" + total[["implementation", "mota", "idf1", "id_switches", "same_as_cpp"]].to_string(index=False)
    )


if __name__ == "__main__":
    main()
