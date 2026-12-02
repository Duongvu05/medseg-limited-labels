"""Training and evaluation of a single run (U-Net, frozen SAM, adapted SAM and cross-site)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode

from .common import RUN_ROOT, atomic_json, safe_name, seed_everything, write_csv
from .data import load_cache, load_manifest, restore_prediction
from .metrics import metric_dict
from .models import (
    build_unet,
    load_sam,
    predict_frozen_sam,
    prompt_from_mask,
    sam_adapter_forward,
    sam_full_res_logits,
    sam_low_res_target,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CacheDataset(Dataset):
    def __init__(self, rows: list[dict], augment: bool = False, seed: int = 0) -> None:
        self.rows = rows
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        image, mask, _ = load_cache(self.rows[index])
        image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        mask_tensor = torch.from_numpy(mask[None]).float()
        if self.augment:
            generator = torch.Generator().manual_seed(self.seed + index * 997)
            if torch.rand((), generator=generator) < 0.5:
                image = image.flip(-1)
                mask_tensor = mask_tensor.flip(-1)
            angle = float(torch.rand((), generator=generator) * 20.0 - 10.0)
            scale = float(torch.rand((), generator=generator) * 0.2 + 0.9)
            image = TF.affine(
                image, angle, [0, 0], scale, [0.0, 0.0], interpolation=InterpolationMode.BILINEAR
            )
            mask_tensor = TF.affine(
                mask_tensor,
                angle,
                [0, 0],
                scale,
                [0.0, 0.0],
                interpolation=InterpolationMode.NEAREST,
            )
            if self.rows[index]["dataset"] != "chest":
                brightness = float(torch.rand((), generator=generator) * 0.2 + 0.9)
                contrast = float(torch.rand((), generator=generator) * 0.2 + 0.9)
                image = TF.adjust_brightness(image, brightness)
                image = TF.adjust_contrast(image, contrast)
        return image, mask_tensor


def _loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probabilities = torch.sigmoid(logits)
    intersection = (probabilities * target).flatten(1).sum(1)
    dice = (2 * intersection + 1.0) / (
        probabilities.flatten(1).sum(1) + target.flatten(1).sum(1) + 1.0
    )
    return bce + (1.0 - dice.mean())


def _sam_multimask() -> bool:
    """Whether SAM returns three candidate masks and keeps the one with the highest predicted
    IoU. Set MEDSEG_SAM_MULTIMASK=0 for the single-mask output."""
    return os.environ.get("MEDSEG_SAM_MULTIMASK", "1") != "0"


def _sam_adapter_loss(
    low: torch.Tensor, iou_pred: torch.Tensor, target_low: torch.Tensor
) -> torch.Tensor:
    """Mask loss of the best candidate plus the IoU-head regression loss.

    As in SAM training, only the candidate with the lowest mask loss is trained on, and the
    IoU head learns the true IoU of every candidate so it can select masks at test time.
    """
    candidates = torch.stack([_loss(low[:, k : k + 1], target_low) for k in range(low.shape[1])])
    with torch.no_grad():
        predicted = (low > 0).float()
        intersection = (predicted * target_low).flatten(2).sum(2)
        union = ((predicted + target_low) > 0).float().flatten(2).sum(2)
        true_iou = torch.where(
            union > 0, intersection / union.clamp(min=1.0), torch.ones_like(union)
        )
    return candidates.min() + F.mse_loss(iou_pred, true_iou)


def _run_dir(cfg: dict) -> Path:
    return RUN_ROOT / "results" / cfg["run_id"]


def _summary_path(cfg: dict) -> Path:
    return _run_dir(cfg) / "summary.json"


def _status_path(cfg: dict) -> Path:
    return RUN_ROOT / "status" / f"{cfg['run_id']}.json"


def _write_status(cfg: dict, status: str, **extra) -> None:
    payload = {
        "run_id": cfg["run_id"],
        "queue_index": cfg.get("queue_index"),
        "status": status,
        "updated_at": time.time(),
        **extra,
    }
    atomic_json(_status_path(cfg), payload)


def _restore_target(mask: np.ndarray, meta: dict) -> np.ndarray:
    crop = mask[
        meta["top"] : meta["top"] + meta["height"], meta["left"] : meta["left"] + meta["width"]
    ]
    return (
        np.asarray(
            Image.fromarray((crop > 0).astype(np.uint8) * 255).resize(
                (meta["orig_w"], meta["orig_h"]), Image.Resampling.NEAREST
            )
        )
        > 0
    )


def _save_metrics(cfg: dict, rows: list[dict], started: float) -> dict:
    output = _run_dir(cfg)
    output.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    write_csv(output / "metrics_per_image.csv", rows, fields)
    numeric = {}
    for key in fields:
        try:
            values = [float(row[key]) for row in rows if row.get(key) not in (None, "")]
        except (TypeError, ValueError):
            continue
        if values and key not in {"dataset", "image_id", "site", "source_site", "target_site"}:
            numeric[f"{key}_mean"] = float(
                np.nanmean(np.where(np.isfinite(values), values, np.nan))
            )
            numeric[f"{key}_std"] = float(np.nanstd(np.where(np.isfinite(values), values, np.nan)))
    summary = {
        **cfg,
        **numeric,
        "n_images": len(rows),
        "wall_seconds": time.time() - started,
        "device": str(DEVICE),
    }
    atomic_json(output / "summary.json", summary)
    return summary


@torch.no_grad()
def _eval_unet(model, rows: list[dict], cfg: dict, split: str = "test") -> list[dict]:
    model.eval()
    output = _run_dir(cfg)
    prediction_dir = output / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    values = []
    for row in rows:
        image, mask, meta = load_cache(row)
        tensor = torch.from_numpy(image.transpose(2, 0, 1)).float().div(255).unsqueeze(0).to(DEVICE)
        prediction = (torch.sigmoid(model(tensor))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
        restored = restore_prediction(prediction, meta)
        target = _restore_target(mask, meta)
        values.append(
            {
                "dataset": row["dataset"],
                "image_id": row["image_id"],
                "site": row["site"],
                "split": split,
                **metric_dict(restored, target),
            }
        )
        np.savez_compressed(
            prediction_dir / f"{safe_name(row['image_id'])}.npz",
            prediction=restored.astype(np.uint8),
            target=target.astype(np.uint8),
        )
    return values


def train_unet(
    cfg: dict,
    train_rows: list[dict] | None = None,
    val_rows: list[dict] | None = None,
    test_rows: list[dict] | None = None,
    model_kind: str | None = None,
) -> dict:
    started = time.time()
    seed_everything(int(cfg["seed"]))
    dataset = cfg["dataset"]
    fraction = int(cfg["label_fraction"])
    train_rows = train_rows or load_manifest(dataset, "train", fraction, int(cfg["seed"]))
    val_rows = val_rows or load_manifest(dataset, "val")
    test_rows = test_rows or load_manifest(dataset, "test")
    kind = model_kind or cfg["model"]
    model = build_unet(kind).to(DEVICE)
    batch_size = int(os.environ.get("MEDSEG_BATCH_SIZE", "16"))
    epochs = int(os.environ.get("MEDSEG_MAX_EPOCHS", "100"))
    patience = int(os.environ.get("MEDSEG_PATIENCE", "15"))
    loader = DataLoader(
        CacheDataset(train_rows, True, int(cfg["seed"])),
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(os.environ.get("MEDSEG_NUM_WORKERS", "8")),
        pin_memory=DEVICE.type == "cuda",
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3 if kind == "unet_scratch" else 3e-4, weight_decay=1e-4
    )
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
    best = -1.0
    stale = 0
    output = _run_dir(cfg)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint.pt"
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for images, masks in loader:
            images, masks = (
                images.to(DEVICE, non_blocking=True),
                masks.to(DEVICE, non_blocking=True),
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = _loss(model(images), masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        validation = _eval_unet(model, val_rows, cfg, "val")
        val_dice = float(np.mean([row["dice"] for row in validation])) if validation else 0.0
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_dice": val_dice})
        if val_dice > best + 1e-4:
            best, stale = val_dice, 0
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch}, checkpoint)
        else:
            stale += 1
        if stale >= patience:
            break
    atomic_json(output / "history.json", {"history": history})
    checkpoint_data = torch.load(checkpoint, map_location=DEVICE)
    model.load_state_dict(checkpoint_data["model"])
    metrics = _eval_unet(model, test_rows, cfg, "test")
    return _save_metrics(cfg, metrics, started)


def _image_and_mask(row: dict) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(Image.open(row["image_path"]).convert("RGB"))
    mask = np.asarray(Image.open(row["mask_path"]).convert("L")) > 0
    return image, mask


def cache_embeddings(sam, predictor, rows: list[dict], dataset: str) -> dict[str, Path]:
    directory = RUN_ROOT / "embeddings" / dataset
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for row in rows:
        path = directory / f"{safe_name(row['image_id'])}.pt"
        if not path.exists():
            image, _ = _image_and_mask(row)
            predictor.set_image(image)
            torch.save(
                {
                    "embedding": predictor.get_image_embedding().detach().cpu(),
                    "shape": image.shape[:2],
                },
                path,
            )
        paths[row["image_id"]] = path
    return paths


def _sam_rows(cfg: dict, split: str, fraction: int | None = None) -> list[dict]:
    if fraction is not None:
        return load_manifest(cfg["dataset"], split, fraction, int(cfg["seed"]))
    return load_manifest(cfg["dataset"], split)


def run_frozen_sam(cfg: dict, noise: float | None = None) -> dict:
    started = time.time()
    seed_everything(int(cfg["seed"]))
    sam, predictor, checkpoint = load_sam(DEVICE)
    rows = _sam_rows(cfg, "test")
    output = _run_dir(cfg)
    output.mkdir(parents=True, exist_ok=True)
    (output / "predictions").mkdir(parents=True, exist_ok=True)
    metrics = []
    for index, row in enumerate(rows):
        image, target = _image_and_mask(row)
        prompt_kind = "noisy_box" if cfg["prompt"].startswith("jitter") else cfg["prompt"]
        jitter = noise if noise is not None else (0.10 if prompt_kind == "noisy_box" else 0.0)
        if cfg["prompt"].startswith("jitter_"):
            jitter = float(cfg["prompt"].split("_")[1]) / 100
        prompt = prompt_from_mask(target, prompt_kind, int(cfg["seed"]) + index, jitter)
        prediction = predict_frozen_sam(predictor, image, prompt, _sam_multimask())
        metrics.append(
            {
                "dataset": row["dataset"],
                "image_id": row["image_id"],
                "site": row["site"],
                "split": "test",
                "prompt": cfg["prompt"],
                "checkpoint": str(checkpoint),
                **metric_dict(prediction, target),
            }
        )
        np.savez_compressed(
            output / "predictions" / f"{safe_name(row['image_id'])}.npz",
            prediction=prediction,
            target=target,
        )
    return _save_metrics(cfg, metrics, started)


def train_sam_adapter(cfg: dict) -> dict:
    started = time.time()
    seed_everything(int(cfg["seed"]))
    sam, predictor, checkpoint = load_sam(DEVICE)
    for parameter in sam.image_encoder.parameters():
        parameter.requires_grad = False
    for parameter in sam.prompt_encoder.parameters():
        parameter.requires_grad = True
    for parameter in sam.mask_decoder.parameters():
        parameter.requires_grad = True
    train = _sam_rows(cfg, "train", int(cfg["label_fraction"]))
    val = _sam_rows(cfg, "val")
    test = _sam_rows(cfg, "test")
    all_rows = train + val + test
    embeddings = cache_embeddings(sam, predictor, all_rows, cfg["dataset"])
    parameters = [
        parameter for parameter in sam.prompt_encoder.parameters() if parameter.requires_grad
    ] + [parameter for parameter in sam.mask_decoder.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=1e-4)
    multimask = _sam_multimask()
    epochs = int(os.environ.get("MEDSEG_SAM_EPOCHS", "50"))
    patience = int(os.environ.get("MEDSEG_SAM_PATIENCE", "10"))
    output = _run_dir(cfg)
    output.mkdir(parents=True, exist_ok=True)
    best = -1.0
    stale = 0
    checkpoint_path = output / "checkpoint.pt"
    history = []
    for epoch in range(1, epochs + 1):
        sam.prompt_encoder.train()
        sam.mask_decoder.train()
        losses = []
        for index, row in enumerate(train):
            _, target = _image_and_mask(row)
            embedding = torch.load(embeddings[row["image_id"]], map_location=DEVICE)[
                "embedding"
            ].to(DEVICE)
            prompt = prompt_from_mask(target, cfg["prompt"], int(cfg["seed"]) + index)
            optimizer.zero_grad(set_to_none=True)
            low, iou_pred = sam_adapter_forward(sam, embedding, prompt, target.shape, multimask)
            target_low = sam_low_res_target(sam, target, (int(low.shape[-2]), int(low.shape[-1])))
            loss = _sam_adapter_loss(low, iou_pred, target_low)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        sam.eval()
        validation = _eval_sam_adapter(sam, val, cfg, embeddings, "val")
        val_dice = float(np.mean([row["dice"] for row in validation])) if validation else 0.0
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_dice": val_dice})
        if val_dice > best + 1e-4:
            best, stale = val_dice, 0
            torch.save(
                {
                    "prompt_encoder": sam.prompt_encoder.state_dict(),
                    "mask_decoder": sam.mask_decoder.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                },
                checkpoint_path,
            )
        else:
            stale += 1
        if stale >= patience:
            break
    atomic_json(output / "history.json", {"history": history})
    saved = torch.load(checkpoint_path, map_location=DEVICE)
    sam.prompt_encoder.load_state_dict(saved["prompt_encoder"])
    sam.mask_decoder.load_state_dict(saved["mask_decoder"])
    metrics = _eval_sam_adapter(sam, test, cfg, embeddings, "test")
    result = _save_metrics(cfg, metrics, started)
    result["sam_checkpoint"] = str(checkpoint)
    atomic_json(output / "summary.json", result)
    return result


@torch.no_grad()
def _eval_sam_adapter(
    sam, rows: list[dict], cfg: dict, embeddings: dict[str, Path], split: str
) -> list[dict]:
    values = []
    multimask = _sam_multimask()
    output = _run_dir(cfg)
    (output / "predictions").mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows):
        image, target = _image_and_mask(row)
        embedding = torch.load(embeddings[row["image_id"]], map_location=DEVICE)["embedding"].to(
            DEVICE
        )
        prompt = prompt_from_mask(target, cfg["prompt"], int(cfg["seed"]) + index)
        low, iou_pred = sam_adapter_forward(sam, embedding, prompt, target.shape, multimask)
        # Keep the candidate with the highest predicted IoU, as frozen SAM does.
        best = int(torch.argmax(iou_pred[0]))
        logits = sam_full_res_logits(sam, low[:, best : best + 1], target.shape)
        prediction = (logits[0, 0] > 0).cpu().numpy().astype(np.uint8)
        values.append(
            {
                "dataset": row["dataset"],
                "image_id": row["image_id"],
                "site": row["site"],
                "split": split,
                "prompt": cfg["prompt"],
                **metric_dict(prediction, target),
            }
        )
        if split == "test":
            np.savez_compressed(
                output / "predictions" / f"{safe_name(row['image_id'])}.npz",
                prediction=prediction,
                target=target,
            )
    return values


def run_analysis(cfg: dict) -> dict:
    from .aggregate import aggregate

    return aggregate(cfg["model"], RUN_ROOT)


def run_one(cfg: dict) -> dict:
    if _summary_path(cfg).exists():
        _write_status(cfg, "done", skipped=True, result=str(_summary_path(cfg)))
        return json.loads(_summary_path(cfg).read_text())
    _write_status(cfg, "running", started_at=time.time(), result=str(_summary_path(cfg)))
    try:
        if cfg["model"] in {"unet_scratch", "unet_pretrained", "unet_random"}:
            result = train_unet(cfg)
        elif cfg["model"] == "sam_frozen" or cfg["model"] == "sam_noise":
            result = run_frozen_sam(cfg)
        elif cfg["model"] == "sam_adapted":
            result = train_sam_adapter(cfg)
        elif cfg["model"] == "sam_epoch0":
            from .pipeline import run_epoch0_audit

            result = run_epoch0_audit(cfg)
        elif cfg["model"] == "unet_to_sam":
            from .pipeline import run_unet_to_sam

            result = run_unet_to_sam(cfg)
        elif cfg["model"] == "cross_site":
            result = run_cross_site(cfg)
        elif cfg["model"] in {"efficiency", "failure_analysis", "qualitative"}:
            result = run_analysis(cfg)
        elif cfg["model"] == "audit":
            from .data import audit_manifest

            result = audit_manifest()
            atomic_json(_summary_path(cfg), {**cfg, **result})
        else:
            raise ValueError(f"Unsupported model {cfg['model']}")
        if not _summary_path(cfg).exists():
            atomic_json(_summary_path(cfg), {**cfg, **result})
        _write_status(cfg, "done", finished_at=time.time(), result=str(_summary_path(cfg)))
        return result
    except Exception as error:
        _write_status(cfg, "failed", finished_at=time.time(), error=repr(error))
        raise


def run_cross_site(cfg: dict) -> dict:
    started = time.time()
    rows = load_manifest("chest")
    sites = sorted({row["site"] for row in rows})
    all_metrics = []
    for source in sites:
        for target in sites:
            if source == target:
                continue
            train_rows = [row for row in rows if row["site"] == source and row["split"] == "train"]
            test_rows = [row for row in rows if row["site"] == target and row["split"] == "test"]
            local = {
                **cfg,
                "run_id": cfg["run_id"] + f"__{source}_to_{target}",
                "model": "unet_pretrained",
                "dataset": "chest",
            }
            model = build_unet("unet_pretrained").to(DEVICE)
            loader = DataLoader(
                CacheDataset(train_rows, True, int(cfg["seed"])),
                batch_size=16,
                shuffle=True,
                num_workers=int(os.environ.get("MEDSEG_NUM_WORKERS", "8")),
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
            for _ in range(int(os.environ.get("MEDSEG_CROSS_SITE_EPOCHS", "30"))):
                model.train()
                for images, masks in loader:
                    optimizer.zero_grad(set_to_none=True)
                    loss = _loss(model(images.to(DEVICE)), masks.to(DEVICE))
                    loss.backward()
                    optimizer.step()
            values = _eval_unet(model, test_rows, local, "test")
            for value in values:
                value.update({"source_site": source, "target_site": target})
            all_metrics.extend(values)
    return _save_metrics(cfg, all_metrics, started)
