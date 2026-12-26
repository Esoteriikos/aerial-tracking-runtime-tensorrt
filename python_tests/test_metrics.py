import pandas as pd

from aerialtrack.metrics import EVAL_CATEGORIES, by_frame, evaluate_sequence, filter_frame
from aerialtrack.visdrone import GT_COLUMNS


def gt_frame(frame: int, boxes: list[tuple[int, float, float, int, int]]) -> list[list]:
    # (id, x, y, category, score)
    return [[frame, i, x, y, 20, 20, s, c, 0, 0] for i, x, y, c, s in boxes]


def make_gt(rows: list[list]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=GT_COLUMNS)


def make_pred(rows: list[tuple[int, int, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [[f, i, x, y, 20, 20, 0.9, 3, -1, 0] for f, i, x, y in rows],
        columns=["frame", "id", "x", "y", "w", "h", "score", "class_id", "unused", "predicted"],
    )


def test_perfect_tracking_scores_one():
    rows = []
    preds = []
    for f in range(1, 11):
        rows += gt_frame(f, [(1, 10.0 + f, 10.0, 4, 1), (2, 200.0, 50.0 + f, 1, 1)])
        preds += [(f, 7, 10.0 + f, 10.0), (f, 8, 200.0, 50.0 + f)]
    m = evaluate_sequence(make_gt(rows), make_pred(preds), range(1, 11))
    assert m.mota == 1.0
    assert m.idf1 == 1.0
    assert m.id_switches == 0
    assert m.gt_tracks == 2


def test_identity_switch_is_counted():
    rows, preds = [], []
    for f in range(1, 11):
        rows += gt_frame(f, [(1, 10.0, 10.0, 4, 1)])
        preds.append((f, 7 if f <= 5 else 9, 10.0, 10.0))
    m = evaluate_sequence(make_gt(rows), make_pred(preds), range(1, 11))
    assert m.id_switches == 1
    assert m.idf1 < 1.0
    assert m.mota == 0.9


def test_ignored_categories_and_regions_are_not_scored():
    rows = gt_frame(1, [(1, 10.0, 10.0, 2, 1), (2, 100.0, 100.0, 4, 1), (3, 330.0, 330.0, 4, 1)])
    rows += [[1, 99, 300, 300, 100, 100, 0, 0, 0, 0]]  # ignored region around box 3
    preds = make_pred([(1, 5, 10.0, 10.0), (1, 6, 100.0, 100.0), (1, 7, 330.0, 330.0)])
    targets, kept = filter_frame(by_frame(make_gt(rows))[1], by_frame(preds)[1])
    assert list(targets.ids) == [2]
    assert list(kept.ids) == [6]
    m = evaluate_sequence(make_gt(rows), preds, [1])
    assert (m.false_positives, m.misses, m.gt_boxes) == (0, 0, 1)


def test_prediction_on_a_scored_box_survives_an_overlapping_unscored_one():
    rows = gt_frame(1, [(1, 100.0, 100.0, 4, 1), (2, 104.0, 100.0, 2, 1)])
    preds = make_pred([(1, 5, 100.0, 100.0)])
    _, kept = filter_frame(by_frame(make_gt(rows))[1], by_frame(preds)[1])
    assert list(kept.ids) == [5]


def test_only_listed_frames_are_scored():
    rows = gt_frame(1, [(1, 10.0, 10.0, 4, 1)]) + gt_frame(2, [(1, 10.0, 10.0, 4, 1)])
    m = evaluate_sequence(make_gt(rows), make_pred([(1, 5, 10.0, 10.0)]), [1])
    assert m.mota == 1.0


def test_score_zero_gt_is_not_a_target():
    rows = gt_frame(1, [(1, 10.0, 10.0, 4, 0)])
    m = evaluate_sequence(make_gt(rows), make_pred([]), [1])
    assert m.gt_boxes == 0
    assert m.misses == 0


def test_eval_categories_are_the_visdrone_five():
    assert EVAL_CATEGORIES == (1, 4, 5, 6, 9)
