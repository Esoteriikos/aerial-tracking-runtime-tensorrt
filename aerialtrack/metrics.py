"""MOTA, IDF1 and identity switches with the VisDrone-MOT protocol.

* Five categories are scored, without separating them: pedestrian (1), car (4),
  van (5), truck (6), bus (9).
* Boxes that lie mostly (more than half their area) in an ignored region are
  removed from ground truth and predictions.
* Predictions are first matched to every remaining ground-truth box. One matched
  to a box that is not scored (another category, or score 0) is removed, so
  calling a sitting person a pedestrian is not a false positive.
* The rest is CLEAR-MOT and identity matching at IoU 0.5, by ``motmetrics``.
* Only frames that reached the runtime are scored.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass

import motmetrics as mm
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

EVAL_CATEGORIES = (1, 4, 5, 6, 9)
IOU_THRESHOLD = 0.5


@dataclass
class SequenceMetrics:
    sequence: str
    frames: int
    gt_boxes: int
    pred_boxes: int
    mota: float
    motp: float
    idf1: float
    idp: float
    idr: float
    id_true_positives: int
    id_switches: int
    fragmentations: int
    false_positives: int
    misses: int
    recall: float
    precision: float
    mostly_tracked: int
    mostly_lost: int
    gt_tracks: int

    def as_dict(self) -> dict:
        return asdict(self)


class Boxes:
    """Boxes of one frame. ``scored`` and ``region`` describe ground truth."""

    def __init__(self, ids: np.ndarray, xywh: np.ndarray, scored: np.ndarray, region: np.ndarray) -> None:
        self.ids, self.xywh, self.scored, self.region = ids, xywh, scored, region

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, keep: np.ndarray) -> Boxes:
        return Boxes(self.ids[keep], self.xywh[keep], self.scored[keep], self.region[keep])


def by_frame(df: pd.DataFrame) -> dict[int, Boxes]:
    """Split ground truth or predictions into frames."""
    df = df.sort_values("frame", kind="stable")
    if "category" in df:
        region = (df["category"] == 0).to_numpy()
        scored = (df["category"].isin(EVAL_CATEGORIES) & (df["score"] != 0)).to_numpy()
    else:
        region, scored = np.zeros(len(df), dtype=bool), np.ones(len(df), dtype=bool)
    ids = df["id"].to_numpy(dtype=np.int64)
    boxes = Boxes(ids, df[["x", "y", "w", "h"]].to_numpy(dtype=float), scored, region)
    frames, start = np.unique(df["frame"].to_numpy(), return_index=True)
    ends = np.append(start, len(df))[1:]
    return {int(f): boxes[np.arange(s, e)] for f, s, e in zip(frames, start, ends, strict=True)}


def _intersection(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection area for every pair of xywh boxes (a_i, b_j)."""
    left = np.maximum(a[:, None, 0], b[None, :, 0])
    top = np.maximum(a[:, None, 1], b[None, :, 1])
    right = np.minimum(a[:, None, 0] + a[:, None, 2], b[None, :, 0] + b[None, :, 2])
    bottom = np.minimum(a[:, None, 1] + a[:, None, 3], b[None, :, 1] + b[None, :, 3])
    return np.clip(right - left, 0, None) * np.clip(bottom - top, 0, None)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    inter = _intersection(a, b)
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def _in_regions(boxes: np.ndarray, regions: np.ndarray) -> np.ndarray:
    if len(boxes) == 0 or len(regions) == 0:
        return np.zeros(len(boxes), dtype=bool)
    covered = _intersection(boxes, regions) / np.maximum(boxes[:, 2] * boxes[:, 3], 1e-9)[:, None]
    return covered.max(axis=1) > 0.5


def filter_frame(gt: Boxes, pred: Boxes) -> tuple[Boxes, Boxes]:
    """Apply the protocol to one frame: (scored targets, predictions that count)."""
    regions = gt.xywh[gt.region]
    gt = gt[~gt.region]
    gt = gt[~_in_regions(gt.xywh, regions)]
    pred = pred[~_in_regions(pred.xywh, regions)]
    if len(gt) and len(pred) and not gt.scored.all():
        iou = iou_matrix(pred.xywh, gt.xywh)
        # Among equally overlapping boxes prefer the one that is scored.
        value = np.where(iou >= IOU_THRESHOLD, iou + 1e-6 * gt.scored, 0.0)
        rows, cols = linear_sum_assignment(value, maximize=True)
        keep = np.ones(len(pred), dtype=bool)
        keep[rows[(value[rows, cols] > 0) & ~gt.scored[cols]]] = False
        pred = pred[keep]
    return gt[gt.scored], pred


def accumulate(
    gt: pd.DataFrame, pred: pd.DataFrame, frames: Iterable[int]
) -> tuple[mm.MOTAccumulator, int, int]:
    """Return the event log and the number of targets and predictions scored."""
    acc = mm.MOTAccumulator(auto_id=False)
    gt_by, pred_by = by_frame(gt), by_frame(pred)
    nothing = Boxes(np.empty(0, np.int64), np.empty((0, 4)), np.empty(0, bool), np.empty(0, bool))
    n_gt = n_pred = 0
    for frame in frames:
        g, p = filter_frame(gt_by.get(frame, nothing), pred_by.get(frame, nothing))
        dist = 1.0 - iou_matrix(g.xywh, p.xywh)
        dist[dist > 1.0 - IOU_THRESHOLD] = np.nan
        acc.update(g.ids, p.ids, dist, frameid=frame)
        n_gt += len(g)
        n_pred += len(p)
    return acc, n_gt, n_pred


def summarize(acc: mm.MOTAccumulator, name: str, frames: int, n_gt: int, n_pred: int) -> SequenceMetrics:
    names = ["mota", "motp", "idf1", "idp", "idr", "idtp", "recall", "precision", "num_switches"]
    names += ["num_fragmentations", "num_false_positives", "num_misses"]
    names += ["mostly_tracked", "mostly_lost", "num_unique_objects"]
    r = mm.metrics.create().compute(acc, metrics=names, name="seq").iloc[0]
    return SequenceMetrics(
        sequence=name,
        frames=frames,
        gt_boxes=n_gt,
        pred_boxes=n_pred,
        mota=float(r["mota"]),
        motp=float(1.0 - r["motp"]),  # mean IoU of matched boxes
        idf1=float(r["idf1"]),
        idp=float(r["idp"]),
        idr=float(r["idr"]),
        id_true_positives=int(r["idtp"]),
        id_switches=int(r["num_switches"]),
        fragmentations=int(r["num_fragmentations"]),
        false_positives=int(r["num_false_positives"]),
        misses=int(r["num_misses"]),
        recall=float(r["recall"]),
        precision=float(r["precision"]),
        mostly_tracked=int(r["mostly_tracked"]),
        mostly_lost=int(r["mostly_lost"]),
        gt_tracks=int(r["num_unique_objects"]),
    )


def evaluate_sequence(
    gt: pd.DataFrame, pred: pd.DataFrame, frames: Iterable[int], name: str = ""
) -> SequenceMetrics:
    frames = list(frames)
    acc, n_gt, n_pred = accumulate(gt, pred, frames)
    return summarize(acc, name, len(frames), n_gt, n_pred)
