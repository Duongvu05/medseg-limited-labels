"""Per-image segmentation metrics (Dice, IoU, HD95, surface distance, sensitivity, precision)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def _surface(mask: np.ndarray) -> np.ndarray:
    return np.asarray(mask, dtype=bool) ^ ndimage.binary_erosion(mask, border_value=0)


def _surface_distance(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    if not first.any() or not second.any():
        return np.array([], dtype=np.float64)
    distance = np.asarray(ndimage.distance_transform_edt(~second))
    return distance[first]


def metric_dict(
    prediction: np.ndarray, target: np.ndarray, diagonal: float | None = None
) -> dict[str, float]:
    pred = np.asarray(prediction, dtype=bool)
    true = np.asarray(target, dtype=bool)
    intersection = float(np.logical_and(pred, true).sum())
    pred_sum = float(pred.sum())
    true_sum = float(true.sum())
    dice = 1.0 if pred_sum + true_sum == 0 else 2.0 * intersection / (pred_sum + true_sum)
    iou = (
        1.0
        if pred_sum + true_sum - intersection == 0
        else intersection / (pred_sum + true_sum - intersection)
    )
    sensitivity = (
        1.0 if true_sum == 0 and pred_sum == 0 else (intersection / true_sum if true_sum else 0.0)
    )
    precision = (
        1.0 if pred_sum == 0 and true_sum == 0 else (intersection / pred_sum if pred_sum else 0.0)
    )
    pred_surface = _surface(pred)
    true_surface = _surface(true)
    if pred_surface.any() and true_surface.any():
        first = _surface_distance(pred_surface, true_surface)
        second = _surface_distance(true_surface, pred_surface)
        distances = np.concatenate([first, second])
        hd95 = float(np.percentile(distances, 95))
        assd = float(distances.mean())
    elif not pred.any() and not true.any():
        hd95 = 0.0
        assd = 0.0
    else:
        hd95 = float("inf")
        assd = float("inf")
    scale = float(diagonal or np.hypot(*true.shape))
    return {
        "dice": float(dice),
        "iou": float(iou),
        "hd95_px": hd95,
        "hd95_norm": hd95 / scale if np.isfinite(hd95) and scale else float("inf"),
        "assd_px": assd,
        "sensitivity": float(sensitivity),
        "precision": float(precision),
        "pred_empty": float(not pred.any()),
        "target_empty": float(not true.any()),
    }


def synthetic_metric_tests() -> None:
    mask = np.zeros((16, 16), dtype=bool)
    mask[4:12, 4:12] = True
    perfect = metric_dict(mask, mask)
    assert perfect["dice"] == 1.0 and perfect["hd95_px"] == 0.0
    empty = metric_dict(np.zeros_like(mask), np.zeros_like(mask))
    assert empty["dice"] == 1.0 and empty["assd_px"] == 0.0
    shifted = metric_dict(np.roll(mask, 2, axis=0), mask)
    assert 0.0 < shifted["dice"] < 1.0 and np.isfinite(shifted["hd95_px"])
