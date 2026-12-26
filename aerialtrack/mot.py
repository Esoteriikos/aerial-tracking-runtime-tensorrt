"""Tracker output in MOTChallenge text format."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

MOT_COLUMNS = ["frame", "id", "x", "y", "w", "h", "score", "class_id", "unused", "predicted"]


def read_mot(path: str | Path) -> pd.DataFrame:
    """Read ``track.txt`` written by ``atr_track``.

    Columns: frame, id, x, y, w, h, score, class_id (detector's 0-based VisDrone
    class), unused (-1), predicted (1 when the box came from prediction only).
    """
    path = Path(path)
    if path.stat().st_size == 0:
        return pd.DataFrame(columns=MOT_COLUMNS)
    df = pd.read_csv(path, header=None)
    df = df.iloc[:, : len(MOT_COLUMNS)]
    df.columns = MOT_COLUMNS[: df.shape[1]]
    for c in MOT_COLUMNS:
        if c not in df.columns:
            df[c] = -1
    for c in ("frame", "id", "class_id", "predicted"):
        df[c] = df[c].astype(int)
    return df
