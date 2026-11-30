"""The pipeline box must cover the whole predicted object, for example both lungs."""

import numpy as np

from cv_prj.pipeline import _box_iou, _mask_box


def test_empty_mask_has_no_box():
    assert _mask_box(np.zeros((10, 10), dtype=bool)) is None


def test_two_lungs_share_one_box():
    mask = np.zeros((20, 40), dtype=bool)
    mask[4:16, 3:15] = True
    mask[5:15, 25:37] = True
    assert _mask_box(mask).tolist() == [3.0, 4.0, 36.0, 15.0]


def test_small_speck_is_ignored():
    mask = np.zeros((20, 40), dtype=bool)
    mask[4:16, 3:15] = True
    mask[0, 39] = True
    assert _mask_box(mask).tolist() == [3.0, 4.0, 14.0, 15.0]


def test_box_iou_bounds():
    box = np.array([0, 0, 10, 10], dtype=np.float32)
    assert _box_iou(box, box) == 1.0
    assert _box_iou(None, box) == 0.0
