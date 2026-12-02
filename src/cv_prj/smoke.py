"""Quick checks of the data pipeline, metrics, prompts and GPU memory use."""

from __future__ import annotations

import torch

from .common import REPO_ROOT, RUN_ROOT, atomic_json
from .data import load_cache, load_manifest, restore_prediction
from .metrics import metric_dict, synthetic_metric_tests
from .models import ScratchUNet, build_unet, load_sam, prompt_from_mask, sam_adapter_forward


def _gpu_memory_probe(row: dict) -> dict:
    if not torch.cuda.is_available():
        return {"device": "cpu", "peak_allocated_mb": {}}
    device = torch.device("cuda")
    measured = {}

    def measure(name, action) -> None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        action()
        torch.cuda.synchronize()
        measured[name] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)

    def unet_action(kind: str) -> None:
        model = build_unet(kind).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        images = torch.zeros((16, 3, 512, 512), device=device)
        masks = torch.zeros((16, 1, 512, 512), device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda"):
            logits = model(images)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, masks)
        loss.backward()
        optimizer.step()
        del model, optimizer, images, masks, logits, loss

    measure("unet_scratch", lambda: unet_action("unet_scratch"))
    measure("unet_pretrained", lambda: unet_action("unet_pretrained"))
    sam, predictor, _ = load_sam(device)
    image, mask, _ = load_cache(row)
    prompt = prompt_from_mask(mask, "noisy_box", 17)
    predictor.set_image(image)
    embedding = predictor.get_image_embedding()
    for parameter in sam.image_encoder.parameters():
        parameter.requires_grad = False

    def sam_action() -> None:
        for parameter in sam.prompt_encoder.parameters():
            parameter.requires_grad = True
        for parameter in sam.mask_decoder.parameters():
            parameter.requires_grad = True
        low, _ = sam_adapter_forward(sam, embedding, prompt, image.shape[:2])
        target = torch.zeros_like(low)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(low, target)
        loss.backward()
        del low, target, loss

    measure("sam_adapted", sam_action)
    del sam, predictor, embedding
    torch.cuda.empty_cache()
    report = {
        "device": torch.cuda.get_device_name(device),
        "peak_allocated_mb": measured,
        "headroom_mb": 4096,
    }
    atomic_json(RUN_ROOT / "smoke_gpu_memory.json", report)
    return report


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
            checks.append(
                {
                    "image_id": row["image_id"],
                    "shape": list(restored.shape),
                    "dice_identity": perfect["dice"],
                }
            )
        report["datasets"][dataset] = {
            "n": len(checks),
            "checks": checks,
            "alignment": "passed",
            "inverse_resize": "passed",
            "prompt_coordinates": "passed",
        }
    report["gpu_memory"] = _gpu_memory_probe(load_manifest("chest", "test")[0])
    path = REPO_ROOT / "docs" / "smoke_test.json"
    atomic_json(path, report)
    return report
