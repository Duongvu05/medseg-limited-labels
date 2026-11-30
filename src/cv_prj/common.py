"""Paths, seeds, shared constants and small file helpers used by every module."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
# Data and run outputs live outside version control. Override them with MEDSEG_DATA and MEDSEG_RUNS.
DATA_ROOT = Path(os.environ.get("MEDSEG_DATA", REPO_ROOT / "data"))
RUN_ROOT = Path(os.environ.get("MEDSEG_RUNS", REPO_ROOT / "runs"))
SEEDS = (17, 29, 43)
FRACTIONS = (5, 10, 25, 50, 100)
# Dataset ids and the names used in figures and tables.
DATASETS = [("kvasir", "Kvasir-SEG"), ("isic", "ISIC 2018"), ("chest", "Chest X-ray")]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def sha1_file(path: str | Path) -> str:
    digest = hashlib.sha1()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def phash_file(path: str | Path) -> str:
    image = Image.open(path).convert("L").resize((32, 32))
    values = np.asarray(image, dtype=np.float32)
    spectrum = np.fft.fft2(values)
    low = np.abs(spectrum[:8, :8])
    return "".join("1" if value >= np.median(low) else "0" for value in low.ravel())


def atomic_json(path: str | Path, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    temporary.replace(target)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: str | Path, rows: list[dict], fieldnames: list[str]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)


def safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in value)


def image_id_from_row(row: dict) -> str:
    return safe_name(str(row.get("image_id") or row.get("id") or row.get("stem") or "sample"))
