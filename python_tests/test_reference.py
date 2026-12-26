import numpy as np
import pytest

from aerialtrack.metrics import iou_matrix
from aerialtrack.reference import pixel_iou


def test_pixel_iou_counts_whole_pixels():
    a = np.array([[0.0, 0.0, 9.0, 9.0]])  # 10 by 10 pixels
    b = np.array([[5.0, 0.0, 14.0, 9.0]])
    assert pixel_iou(a, b)[0, 0] == pytest.approx(50 / 150)


def test_without_the_extra_pixel_it_is_the_iou_used_for_scoring():
    rng = np.random.default_rng(0)
    xywh = rng.uniform(1, 50, (2, 20, 4))
    corners = xywh.copy()
    corners[..., 2:] += corners[..., :2]
    np.testing.assert_allclose(pixel_iou(corners[0], corners[1], extra=0), iou_matrix(xywh[0], xywh[1]))
