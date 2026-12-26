"""Fetch VisDrone2019-MOT validation sequences and write them in MOTChallenge layout.

Source: the Hugging Face dataset ``Voxel51/visdrone-mot``, an export of the
official validation split (7 sequences, 2846 frames). The VisDrone authors allow
academic use only; the Hugging Face card says CC BY-SA 3.0. Follow the stricter
terms. No frame or label is part of this repository.

Output layout (``data/visdrone-mot-val/<sequence>/``):
    img1/000001.jpg ...
    gt/gt.txt       VisDrone-MOT format:
                    frame,id,x,y,w,h,score,category,truncation,occlusion
                    category uses VisDrone's 0..11 numbering (0 = ignored
                    region, 1 pedestrian, 2 people, 3 bicycle, 4 car, 5 van,
                    6 truck, 7 tricycle, 8 awning-tricycle, 9 bus, 10 motor,
                    11 others); score 0 marks boxes the protocol ignores.
                    Truncation is not in the mirror and is written as 0.
    seqinfo.ini     MOTChallenge sequence info.

Usage:
    python scripts/download_data.py --sequence uav0000086_00000_v
    python scripts/download_data.py --all
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.utils import disable_progress_bars

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "visdrone-mot-val"
REPO = "Voxel51/visdrone-mot"
FPS = 30  # VisDrone does not publish a frame rate; 30 is the usual assumption

CATEGORY = {
    "ignored_region": 0,
    "pedestrian": 1,
    "people": 2,
    "bicycle": 3,
    "car": 4,
    "van": 5,
    "truck": 6,
    "tricycle": 7,
    "awning-tricycle": 8,
    "bus": 9,
    "motor": 10,
    "others": 11,
}


def load_samples() -> list[dict]:
    path = hf_hub_download(REPO, "samples.json", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        return json.load(f)["samples"]


def sequences(samples: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for s in samples:
        out.setdefault(s["scene_id"], []).append(s)
    for v in out.values():
        v.sort(key=lambda s: s["frame_number"])
    return out


def write_sequence(name: str, frames: list[dict], force: bool = False) -> Path:
    seq_dir = DATA / name
    img_dir = seq_dir / "img1"
    gt_dir = seq_dir / "gt"
    if (gt_dir / "gt.txt").exists() and not force and len(list(img_dir.glob("*.jpg"))) == len(frames):
        print(f"{name}: already present ({len(frames)} frames)")
        return seq_dir
    img_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    wanted = [s["filepath"] for s in frames]
    snap = Path(snapshot_download(REPO, repo_type="dataset", allow_patterns=wanted))

    w = frames[0]["metadata"]["width"]
    h = frames[0]["metadata"]["height"]
    rows: list[str] = []
    for s in frames:
        fidx = s["frame_number"]
        src = snap / s["filepath"]
        dst = img_dir / f"{fidx:06d}.jpg"
        if not dst.exists():
            shutil.copyfile(src, dst)
        for d in s.get("detections") or []:
            bx, by, bw, bh = d["bounding_box"]
            cat = CATEGORY.get(d["label"], 11)
            score = 0 if (d.get("confidence", 1.0) == 0 or cat == 0) else 1
            rows.append(
                f"{fidx},{d['index']},{bx * w:.2f},{by * h:.2f},{bw * w:.2f},{bh * h:.2f},"
                f"{score},{cat},0,{int(d.get('occlusion', 0))}"
            )
    (gt_dir / "gt.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (seq_dir / "seqinfo.ini").write_text(
        "[Sequence]\n"
        f"name={name}\n"
        "imDir=img1\n"
        f"frameRate={FPS}\n"
        f"seqLength={len(frames)}\n"
        f"imWidth={w}\n"
        f"imHeight={h}\n"
        "imExt=.jpg\n",
        encoding="utf-8",
    )
    print(f"{name}: {len(frames)} frames, {len(rows)} boxes, {w}x{h} -> {seq_dir}")
    return seq_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequence", action="append", default=[], help="sequence name; repeatable")
    ap.add_argument("--all", action="store_true", help="all 7 validation sequences")
    ap.add_argument("--list", action="store_true", help="list sequences and exit")
    ap.add_argument("--force", action="store_true", help="rewrite even if present")
    args = ap.parse_args()
    disable_progress_bars()

    seqs = sequences(load_samples())
    if args.list:
        for name, frames in sorted(seqs.items()):
            size = frames[0]["metadata"]
            print(f"{name}\t{len(frames)} frames\t{size['width']}x{size['height']}")
        return
    names = sorted(seqs) if args.all else args.sequence
    if not names:
        print("give --sequence NAME (repeatable), --all, or --list", file=sys.stderr)
        sys.exit(2)
    for name in names:
        if name not in seqs:
            sys.exit(f"unknown sequence {name}; known: {sorted(seqs)}")
        write_sequence(name, seqs[name], force=args.force)


if __name__ == "__main__":
    main()
