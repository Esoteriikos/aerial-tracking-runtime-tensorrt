"""Per-frame latency log written by ``atr_track`` (``latency.jsonl``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_latency(path: str | Path) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def summarize_latency(df: pd.DataFrame, budget_ms: float = 0) -> dict:
    """Percentiles over frames; latency runs from a frame's arrival to its tracks."""
    lat = df["latency_ms"].to_numpy(dtype=float)
    det = df.loc[df["detector_ran"], "detect_ms"].to_numpy(dtype=float)

    def pct(values: np.ndarray, q: float) -> float:
        return float(np.percentile(values, q)) if len(values) else float("nan")

    return {
        "frames": int(len(df)),
        "detector_runs": int((df["detections"] if "detections" in df else df["detector_ran"]).sum()),
        "latency_p50_ms": pct(lat, 50),
        "latency_p95_ms": pct(lat, 95),
        "latency_p99_ms": pct(lat, 99),
        "detect_p50_ms": pct(det, 50),
        "detect_p95_ms": pct(det, 95),
        "budget_ms": float(budget_ms),
        "deadline_missed": int((lat > budget_ms).sum()) if budget_ms > 0 else 0,
        "reasons": {k: int(v) for k, v in df["reason"].value_counts().items()},
    }
