"""Metric checks on tiny synthetic masks."""

import numpy as np

from cv_prj.metrics import metric_dict


def _square(top: int, left: int, size: int = 4) -> np.ndarray:
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[top : top + size, left : left + size] = 1
    return mask


def test_identical_masks_score_one():
    mask = _square(4, 4)
    result = metric_dict(mask, mask)
    assert result["dice"] == 1.0
    assert result["iou"] == 1.0


def test_disjoint_masks_score_zero():
    result = metric_dict(_square(0, 0), _square(10, 10))
    assert result["dice"] == 0.0
    assert result["iou"] == 0.0


def test_half_overlap_dice():
    result = metric_dict(_square(4, 4), _square(4, 6))
    assert abs(result["dice"] - 0.5) < 1e-6
