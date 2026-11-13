"""Mean Teacher semi-supervised training for U-Net ImageNet.

Setting
- Labeled set. The same nested labeled subset used by the supervised U-Net ImageNet
  run at the same fraction and seed (load_manifest(dataset, "train", fraction, seed)).
- Unlabeled set. The remaining images of the same training split. Their masks are
  dropped when the cache is read and never reach the loss. Validation and test
  images are never used for training.
- Validation and test sets, preprocessing, optimizer, learning rate, batch size,
  maximum epochs and early-stopping patience match the supervised baseline.

Method
- Student and teacher are both U-Net ImageNet (ResNet-34 encoder). The teacher is an
  exponential moving average (EMA) of the student weights and receives no gradient.
- Labeled loss. BCE plus Dice on the labeled batch, as in the supervised baseline.
- Unlabeled loss. The teacher predicts on a weak view (random horizontal flip). The
  student sees the same image after a strong photometric perturbation (random
  brightness, contrast and Gaussian noise). Teacher probabilities are turned into hard
  pseudo-labels, and BCE is applied only on pixels where the teacher is confident
  (probability above 0.9 or below 0.1).
- The unlabeled weight ramps up with a sigmoid schedule over the first 20 percent of
  the maximum number of steps.
- The teacher is evaluated on the validation set after every epoch, early stopping
  uses its validation Dice, and the best teacher is evaluated on the test set.
"""
from __future__ import annotations

import argparse
import copy
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .common import RUN_ROOT, atomic_json, seed_everything
from .data import load_cache, load_manifest
from .models import build_unet
from .runner import DEVICE, CacheDataset, _eval_unet, _loss, _run_dir, _save_metrics

EMA_DECAY = 0.99
CONFIDENCE = 0.9
MAX_WEIGHT = 1.0
RAMP_SHARE = 0.2


class UnlabeledDataset(Dataset):
    """Returns images only. The cached mask is discarded on read."""

    def __init__(self, rows: list[dict], seed: int) -> None:
        self.rows = rows
        self.seed = seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> torch.Tensor:
        image, _mask_never_used, _ = load_cache(self.rows[index])
        tensor = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        if torch.rand(()) < 0.5:
            tensor = tensor.flip(-1)
        return tensor


def _strong(images: torch.Tensor) -> torch.Tensor:
    batch = images.shape[0]
    brightness = torch.empty(batch, 1, 1, 1, device=images.device).uniform_(0.75, 1.25)
    contrast = torch.empty(batch, 1, 1, 1, device=images.device).uniform_(0.75, 1.25)
    mean = images.mean(dim=(1, 2, 3), keepdim=True)
    out = (images - mean) * contrast + mean
    out = out * brightness
    out = out + 0.05 * torch.randn_like(out)
    return out.clamp(0.0, 1.0)


def _ramp(step: int, ramp_steps: int) -> float:
    if ramp_steps <= 0 or step >= ramp_steps:
        return MAX_WEIGHT
    phase = 1.0 - step / ramp_steps
    return MAX_WEIGHT * float(np.exp(-5.0 * phase * phase))


@torch.no_grad()
def _update_teacher(teacher: torch.nn.Module, student: torch.nn.Module) -> None:
    for t_param, s_param in zip(teacher.parameters(), student.parameters()):
        t_param.mul_(EMA_DECAY).add_(s_param.detach(), alpha=1.0 - EMA_DECAY)
    for t_buffer, s_buffer in zip(teacher.buffers(), student.buffers()):
        t_buffer.copy_(s_buffer)


def split_rows(dataset: str, fraction: int, seed: int) -> tuple[list[dict], list[dict]]:
    labeled = load_manifest(dataset, "train", fraction, seed)
    train = load_manifest(dataset, "train")
    labeled_ids = {row["image_id"] for row in labeled}
    train_ids = {row["image_id"] for row in train}
    if not labeled_ids <= train_ids:
        raise ValueError("Labeled subset is not contained in the training split")
    unlabeled = [row for row in train if row["image_id"] not in labeled_ids]
    held_out = {row["image_id"] for split in ("val", "test") for row in load_manifest(dataset, split)}
    if held_out & ({row["image_id"] for row in unlabeled} | labeled_ids):
        raise ValueError("Validation or test images leaked into training")
    return labeled, unlabeled


def train_mean_teacher(dataset: str, fraction: int, seed: int = 17) -> dict:
    started = time.time()
    seed_everything(seed)
    cfg = {
        "run_id": f"MT__{dataset}__f{fraction}__pnone__s{seed}",
        "experiment_id": "MT",
        "dataset": dataset,
        "model": "unet_meanteacher",
        "label_fraction": fraction,
        "prompt": "none",
        "seed": seed,
        "ema_decay": EMA_DECAY,
        "confidence": CONFIDENCE,
        "max_weight": MAX_WEIGHT,
    }
    labeled, unlabeled = split_rows(dataset, fraction, seed)
    val_rows = load_manifest(dataset, "val")
    test_rows = load_manifest(dataset, "test")
    batch_size = int(os.environ.get("MEDSEG_BATCH_SIZE", "16"))
    epochs = int(os.environ.get("MEDSEG_MAX_EPOCHS", "100"))
    patience = int(os.environ.get("MEDSEG_PATIENCE", "15"))
    workers = int(os.environ.get("MEDSEG_NUM_WORKERS", "8"))
    labeled_loader = DataLoader(CacheDataset(labeled, True, seed), batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True, drop_last=False)
    unlabeled_loader = DataLoader(UnlabeledDataset(unlabeled, seed), batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True)

    student = build_unet("unet_pretrained").to(DEVICE)
    teacher = copy.deepcopy(student).to(DEVICE)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
    ramp_steps = int(RAMP_SHARE * epochs * len(labeled_loader))

    output = _run_dir(cfg)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "split.json", {"n_labeled": len(labeled), "n_unlabeled": len(unlabeled), "n_val": len(val_rows), "n_test": len(test_rows)})
    checkpoint = output / "checkpoint.pt"
    best, stale, step = -1.0, 0, 0
    history = []
    unlabeled_iter = iter(unlabeled_loader)
    for epoch in range(1, epochs + 1):
        student.train()
        # The teacher always predicts in eval mode so BatchNorm uses running statistics.
        teacher.eval()
        sup_losses, cons_losses, confident = [], [], []
        for images, masks in labeled_loader:
            try:
                weak = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(unlabeled_loader)
                weak = next(unlabeled_iter)
            images, masks = images.to(DEVICE, non_blocking=True), masks.to(DEVICE, non_blocking=True)
            weak = weak.to(DEVICE, non_blocking=True)
            strong = _strong(weak)
            weight = _ramp(step, ramp_steps)
            with torch.no_grad(), torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                teacher_prob = torch.sigmoid(teacher(weak).float())
            pseudo = (teacher_prob >= 0.5).float()
            mask = ((teacher_prob >= CONFIDENCE) | (teacher_prob <= 1.0 - CONFIDENCE)).float()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                sup = _loss(student(images), masks)
                student_logits = student(strong).float()
            per_pixel = F.binary_cross_entropy_with_logits(student_logits, pseudo, reduction="none")
            cons = (per_pixel * mask).sum() / mask.sum().clamp_min(1.0)
            loss = sup + weight * cons
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            _update_teacher(teacher, student)
            step += 1
            sup_losses.append(float(sup.detach().cpu()))
            cons_losses.append(float(cons.detach().cpu()))
            confident.append(float(mask.mean().cpu()))
        validation = _eval_unet(teacher, val_rows, cfg, "val")
        val_dice = float(np.mean([row["dice"] for row in validation])) if validation else 0.0
        history.append({"epoch": epoch, "step": step, "weight": _ramp(step, ramp_steps), "sup_loss": float(np.mean(sup_losses)), "cons_loss": float(np.mean(cons_losses)), "confident_share": float(np.mean(confident)), "val_dice": val_dice})
        print(history[-1], flush=True)
        if val_dice > best + 1e-4:
            best, stale = val_dice, 0
            torch.save({"model": teacher.state_dict(), "config": cfg, "epoch": epoch}, checkpoint)
        else:
            stale += 1
        if stale >= patience:
            break
    atomic_json(output / "history.json", {"history": history})
    teacher.load_state_dict(torch.load(checkpoint, map_location=DEVICE)["model"])
    metrics = _eval_unet(teacher, test_rows, cfg, "test")
    summary = _save_metrics(cfg, metrics, started)
    atomic_json(output / "summary.json", {**cfg, **summary})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--fraction", type=int, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    summary = train_mean_teacher(args.dataset, args.fraction, args.seed)
    print({key: summary[key] for key in ("run_id", "dice_mean") if key in summary})


if __name__ == "__main__":
    main()
