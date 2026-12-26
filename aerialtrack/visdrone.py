"""VisDrone-MOT ground truth."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

GT_COLUMNS = ["frame", "id", "x", "y", "w", "h", "score", "category", "truncation", "occlusion"]


def read_visdrone_gt(path: str | Path) -> pd.DataFrame:
    """Read ``gt/gt.txt`` in VisDrone-MOT format into a DataFrame with GT_COLUMNS."""
    path = Path(path)
    if path.is_dir():
        path = path / "gt" / "gt.txt"
    df = pd.read_csv(path, header=None, names=GT_COLUMNS)
    for c in ("frame", "id", "category", "truncation", "occlusion", "score"):
        df[c] = df[c].astype(int)
    return df


def sequence_length(seq_dir: str | Path) -> int:
    seq_dir = Path(seq_dir)
    ini = seq_dir / "seqinfo.ini"
    if ini.exists():
        for line in ini.read_text().splitlines():
            if line.startswith("seqLength="):
                return int(line.split("=", 1)[1])
    return len(list((seq_dir / "img1").glob("*.jpg")))
