"""Experiments that answer the instructor's first comment.

Two runs live here.

``run_epoch0_audit`` evaluates the untrained SAM adapter. The adapter training loop
never treats epoch 0 as a checkpoint candidate, so this run gives the missing
validation and test Dice. It does not depend on the label fraction.

``run_unet_to_sam`` builds the automatic pipeline. A trained U-Net predicts a mask,
the box of that mask prompts frozen SAM and no ground truth is used at test time.
It also stores the Dice of the ground-truth box prompts for the same images, and a
model-observable uncertainty score for every image. The partial-prompt study is
computed offline from the saved per-image table.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import cast

import numpy as np
import torch
from scipy import ndimage

from .common import RUN_ROOT, atomic_json, seed_everything
from .data import load_cache, restore_prediction
from .metrics import metric_dict
from .models import build_unet, load_sam, prompt_from_mask
from .runner import (
    DEVICE,
    _eval_sam_adapter,
    _image_and_mask,
    _run_dir,
    _sam_rows,
    _save_metrics,
    cache_embeddings,
)


def _limit(rows: list[dict]) -> list[dict]:
    smoke = os.environ.get("MEDSEG_SMOKE_N")
    return rows[: int(smoke)] if smoke else rows


def run_epoch0_audit(cfg: dict) -> dict:
    """Validation and test Dice of the adapter before any training step."""
    started = time.time()
    seed_everything(int(cfg["seed"]))
    sam, predictor, checkpoint = load_sam(DEVICE)
    val = _limit(_sam_rows(cfg, "val"))
    test = _limit(_sam_rows(cfg, "test"))
    embeddings = cache_embeddings(sam, predictor, val + test, cfg["dataset"])
    sam.eval()
    validation = _eval_sam_adapter(sam, val, cfg, embeddings, "val")
    metrics = _eval_sam_adapter(sam, test, cfg, embeddings, "test")
    val_dice = float(np.mean([row["dice"] for row in validation]))
    result = _save_metrics(cfg, metrics, started)
    result.update(
        {
            "epoch0_val_dice": val_dice,
            "epoch0_val_n": len(validation),
            "sam_checkpoint": str(checkpoint),
        }
    )
    atomic_json(_run_dir(cfg) / "summary.json", result)
    return result


def _unet_checkpoint(dataset: str, fraction: int, seed: int) -> Path:
    results = RUN_ROOT / "results"
    # The 5 percent U-Net lives in the B5 family because UP only covers 10 to 100 percent.
    candidates = [
        results / f"UP__{dataset}__f{fraction}__pnone__s{seed}" / "checkpoint.pt",
        results / f"B5__{dataset}__f{fraction}__pnone__munet_pretrained__s{seed}" / "checkpoint.pt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No ImageNet U-Net checkpoint for {dataset} at {fraction} percent. Tried {candidates}"
    )


def _mask_box(mask: np.ndarray, min_share: float = 0.10) -> np.ndarray | None:
    """Box around the predicted object, or None when the mask is empty.

    Components smaller than ``min_share`` of the largest one are treated as noise. Both
    lungs survive this rule, so the box matches how the ground-truth box is built
    (the extent of the whole mask). Taking only the largest component gave a box around
    one lung and a Dice near 0.66 on chest X-ray.
    """
    labels, count = cast("tuple[np.ndarray, int]", ndimage.label(mask))
    if count == 0:
        return None
    sizes = np.asarray(ndimage.sum(mask, labels, index=range(1, count + 1)))
    keep = np.flatnonzero(sizes >= min_share * sizes.max()) + 1
    ys, xs = np.where(np.isin(labels, keep))
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)


def _box_iou(first: np.ndarray | None, second: np.ndarray) -> float:
    if first is None:
        return 0.0
    x0, y0 = max(first[0], second[0]), max(first[1], second[1])
    x1, y1 = min(first[2], second[2]), min(first[3], second[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (
        (first[2] - first[0]) * (first[3] - first[1])
        + (second[2] - second[0]) * (second[3] - second[1])
        - inter
    )
    return float(inter / union) if union > 0 else 0.0


def _sam_box(predictor, box: np.ndarray) -> np.ndarray:
    masks, scores, _ = predictor.predict(box=box, multimask_output=True)
    return masks[int(np.argmax(scores))].astype(np.uint8)


@torch.no_grad()
def run_unet_to_sam(cfg: dict) -> dict:
    """Per-image table for the automatic U-Net to SAM pipeline and its prompt baselines."""
    started = time.time()
    seed_everything(int(cfg["seed"]))
    dataset, fraction, seed = cfg["dataset"], int(cfg["label_fraction"]), int(cfg["seed"])
    # The U-Net architecture is the same for the UP and UR families, so the weights come from the saved state dict.
    model = build_unet("unet_random").to(DEVICE)
    state = torch.load(_unet_checkpoint(dataset, fraction, seed), map_location=DEVICE)
    model.load_state_dict(state["model"])
    model.eval()
    sam, predictor, checkpoint = load_sam(DEVICE)
    rows = _limit(_sam_rows(cfg, "test"))
    output = _run_dir(cfg)
    output.mkdir(parents=True, exist_ok=True)
    metrics = []
    for index, row in enumerate(rows):
        image, target = _image_and_mask(row)
        cache_image, _, meta = load_cache(row)
        tensor = (
            torch.from_numpy(cache_image.transpose(2, 0, 1))
            .float()
            .div(255)
            .unsqueeze(0)
            .to(DEVICE)
        )
        probability = torch.sigmoid(model(tensor))[0, 0].float().cpu().numpy()
        unet_mask = restore_prediction((probability >= 0.5).astype(np.uint8), meta).astype(bool)
        clipped = np.clip(probability, 1e-6, 1 - 1e-6)
        entropy = float(np.mean(-(clipped * np.log(clipped) + (1 - clipped) * np.log(1 - clipped))))
        box = _mask_box(unet_mask)
        gt_box = prompt_from_mask(target, "box", seed + index)["box"]
        noisy_box = prompt_from_mask(target, "noisy_box", seed + index, 0.10)["box"]
        predictor.set_image(image)
        # The automatic pipeline falls back to the U-Net mask when it predicts nothing.
        auto_mask = _sam_box(predictor, box) if box is not None else unet_mask.astype(np.uint8)
        gt_mask = _sam_box(predictor, gt_box)
        noisy_mask = _sam_box(predictor, noisy_box)
        unet_metrics = metric_dict(unet_mask, target)
        auto_metrics = metric_dict(auto_mask, target)
        metrics.append(
            {
                "dataset": row["dataset"],
                "image_id": row["image_id"],
                "site": row["site"],
                "split": "test",
                "dice": unet_metrics["dice"],
                "unet_dice": unet_metrics["dice"],
                "unet_entropy": entropy,
                "unet_pred_area": float(unet_mask.mean()),
                "unet_pred_empty": float(not unet_mask.any()),
                "autobox_dice": auto_metrics["dice"],
                "autobox_iou": auto_metrics["iou"],
                "autobox_hd95_norm": auto_metrics["hd95_norm"],
                "autobox_pred_empty": float(not np.asarray(auto_mask).any()),
                "autobox_box_iou": _box_iou(box, gt_box),
                "gtbox_dice": metric_dict(gt_mask, target)["dice"],
                "noisybox_dice": metric_dict(noisy_mask, target)["dice"],
                "target_area": float(target.mean()),
            }
        )
    result = _save_metrics(cfg, metrics, started)
    result["sam_checkpoint"] = str(checkpoint)
    atomic_json(output / "summary.json", result)
    return result
