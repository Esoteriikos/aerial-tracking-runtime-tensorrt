"""The original ByteTrack Python code, run on our recordings.

Four files of ``ifzhang/ByteTrack`` (MIT) are downloaded at a fixed commit into
``third_party/``. They import packages that the tracker itself never calls or
uses for one function only; those imports are satisfied here:

- ``torch`` and ``cv2``: imported, not used on this path;
- ``cython_bbox``: one function, the IoU of integer pixel boxes, where a box
  from x1 to x2 is x2 - x1 + 1 wide;
- ``np.float``: removed in NumPy 1.24, it was the built-in ``float``.
"""

from __future__ import annotations

import importlib
import sys
import time
import types
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np

COMMIT = "d1bf0191adff59bc8fcfeaa0b33d3d1642552a99"
FILES = ("basetrack.py", "kalman_filter.py", "matching.py", "byte_tracker.py")
URL = "https://raw.githubusercontent.com/ifzhang/ByteTrack/{commit}/yolox/tracker/{name}"


def fetch(root: Path) -> Path:
    """Download the tracker package once and return the directory to import from."""
    package = root / f"bytetrack-{COMMIT[:8]}" / "yolox" / "tracker"
    package.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = package / name
        for attempt in range(5):
            if dest.exists():
                break
            try:
                with urllib.request.urlopen(URL.format(commit=COMMIT, name=name), timeout=30) as r:
                    dest.write_bytes(r.read())
            except urllib.error.URLError:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
    for d in (package.parent, package):
        (d / "__init__.py").touch()
    return package.parents[1]


def pixel_iou(a: np.ndarray, b: np.ndarray, extra: float = 1.0) -> np.ndarray:
    """``cython_bbox.bbox_overlaps``; ``extra`` = 0 gives the continuous IoU."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(hi - lo + extra, 0, None).prod(axis=2)
    area = [(v[:, 2] - v[:, 0] + extra) * (v[:, 3] - v[:, 1] + extra) for v in (a, b)]
    return inter / (area[0][:, None] + area[1][None, :] - inter)


def load(root: Path, overlaps: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> type:
    """Import ``BYTETracker`` with the given IoU function."""
    path = str(fetch(root))
    for name in [m for m in sys.modules if m == "yolox" or m.startswith("yolox.")]:
        del sys.modules[name]
    for name in ("cv2", "torch", "torch.nn", "torch.nn.functional"):
        sys.modules.setdefault(name, types.ModuleType(name))
    box = types.ModuleType("cython_bbox")
    box.bbox_overlaps = overlaps
    sys.modules["cython_bbox"] = box
    np.float = float
    sys.path.insert(0, path)
    try:
        return importlib.import_module("yolox.tracker.byte_tracker").BYTETracker
    finally:
        sys.path.remove(path)


def track(tracker_class: type, recording: list[dict], classes: set[int]) -> list[str]:
    """Run the reference at its published defaults; rows in MOTChallenge format."""
    sys.modules["yolox.tracker.basetrack"].BaseTrack._count = 0
    args = types.SimpleNamespace(track_thresh=0.5, track_buffer=30, match_thresh=0.8, mot20=False)
    tracker = tracker_class(args, frame_rate=30)
    rows = []
    for frame in recording:
        dets = np.array([d[:5] for d in frame["dets"] if d[5] in classes], dtype=float).reshape(-1, 5)
        dets[:, 2:4] += dets[:, :2]
        for t in tracker.update(dets, (1, 1), (1, 1)):
            x, y, w, h = t.tlwh
            rows.append(
                f"{frame['frame']},{t.track_id},{x:.3f},{y:.3f},{w:.3f},{h:.3f},{t.score:.4f},-1,-1,0"
            )
    return rows
