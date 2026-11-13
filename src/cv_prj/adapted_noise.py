"""Inference-only prompt-noise study for SAM adapted.

Loads the full-label noisy-box checkpoint of SAM adapted for each dataset and
evaluates it on the test split with box jitter of 0, 5, 10 and 20 percent per side.
The prompt rule matches the frozen-SAM noise study, prompt_from_mask(target,
"noisy_box", 17 + test_index, jitter). No training happens and existing run
outputs are never overwritten. Results go to RUN_ROOT/analysis/adapted_noise.
"""
from __future__ import annotations

import argparse
import csv
import math

import numpy as np
import torch
import torch.nn.functional as F

from .common import RUN_ROOT
from .metrics import metric_dict
from .models import load_sam, prompt_from_mask, sam_adapter_forward
from .runner import DEVICE, _image_and_mask, _sam_rows, cache_embeddings

SEED = 17
JITTERS = [0, 5, 10, 20]
DATASETS = ["kvasir", "isic", "chest"]


@torch.no_grad()
def evaluate(dataset: str, out_dir) -> list[dict]:
    run_id = f"S1__{dataset}__f100__pnoisy_box__s17"
    sam, predictor, _ = load_sam(DEVICE)
    saved = torch.load(RUN_ROOT / "results" / run_id / "checkpoint.pt", map_location=DEVICE)
    sam.prompt_encoder.load_state_dict(saved["prompt_encoder"])
    sam.mask_decoder.load_state_dict(saved["mask_decoder"])
    sam.eval()
    cfg = {"dataset": dataset, "seed": SEED}
    rows = _sam_rows(cfg, "test")
    embeddings = cache_embeddings(sam, predictor, rows, dataset)
    summary = []
    for jitter in JITTERS:
        per_image = []
        for index, row in enumerate(rows):
            _, target = _image_and_mask(row)
            embedding = torch.load(embeddings[row["image_id"]], map_location=DEVICE)["embedding"].to(DEVICE)
            prompt = prompt_from_mask(target, "noisy_box", SEED + index, jitter / 100)
            low = sam_adapter_forward(sam, embedding, prompt, target.shape)
            prediction = (F.interpolate(low, size=target.shape, mode="bilinear", align_corners=False)[0, 0].sigmoid().cpu().numpy() >= 0.5).astype(np.uint8)
            per_image.append({"image_id": row["image_id"], **metric_dict(prediction, target)})
        path = out_dir / f"{dataset}_jitter_{jitter}.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(per_image[0]))
            writer.writeheader()
            writer.writerows(per_image)
        hd95 = [value["hd95_norm"] if math.isfinite(value["hd95_norm"]) else 1.0 for value in per_image]
        summary.append({
            "dataset": dataset,
            "model": "sam_adapted",
            "jitter_percent": jitter,
            "n_test": len(per_image),
            "dice": float(np.mean([value["dice"] for value in per_image])),
            "iou": float(np.mean([value["iou"] for value in per_image])),
            "hd95_norm": float(np.mean(hd95)),
        })
        print(summary[-1], flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    args = parser.parse_args()
    out_dir = RUN_ROOT / "analysis" / "adapted_noise"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for dataset in args.datasets:
        summary.extend(evaluate(dataset, out_dir))
    with (out_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
