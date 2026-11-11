from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .common import REPO_ROOT, atomic_json
from .data import load_cache, load_manifest, restore_prediction
from .metrics import synthetic_metric_tests, metric_dict
from .models import ScratchUNet, prompt_from_mask


def run_smoke() -> dict:
    synthetic_metric_tests()
    checkpoint = REPO_ROOT / "smoke_checkpoint.pt"
    model = ScratchUNet()
    torch.save(model.state_dict(), checkpoint)
    reloaded = ScratchUNet()
    reloaded.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    checkpoint.unlink()
    report = {"datasets": {}, "metric_synthetic": "passed", "checkpoint_reload": "passed"}
    for dataset in ("kvasir", "isic", "chest"):
        rows = load_manifest(dataset, "test")[:10]
        checks = []
        for row in rows:
            image, mask, meta = load_cache(row)
            assert image.shape == (512, 512, 3)
            assert mask.shape == (512, 512)
            restored = restore_prediction(mask, meta)
            assert restored.shape == (meta["orig_h"], meta["orig_w"])
            perfect = metric_dict(restored, restored)
            assert perfect["dice"] == 1.0
            prompt = prompt_from_mask(mask, "noisy_box", 17)
            if "box" in prompt:
                x0, y0, x1, y1 = prompt["box"]
                assert 0 <= x0 <= x1 < mask.shape[1]
                assert 0 <= y0 <= y1 < mask.shape[0]
            checks.append({"image_id": row["image_id"], "shape": list(restored.shape), "dice_identity": perfect["dice"]})
        report["datasets"][dataset] = {
            "n": len(checks),
            "checks": checks,
            "alignment": "passed",
            "inverse_resize": "passed",
            "prompt_coordinates": "passed",
        }
    path = REPO_ROOT / "docs" / "smoke_test.json"
    atomic_json(path, report)
    return report

