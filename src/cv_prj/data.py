from __future__ import annotations

import io
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image

from .common import DATA_ROOT, REPO_ROOT, image_id_from_row, phash_file, sha1_file, write_csv


MANIFEST_DIR = REPO_ROOT / "manifests"
PREPARED_ROOT = DATA_ROOT / "prepared"


def _as_image(value) -> Image.Image:
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"]))
        if value.get("path"):
            return Image.open(value["path"])
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value))
    if isinstance(value, str) and Path(value).exists():
        return Image.open(value)
    raise TypeError(f"Cannot decode image value of type {type(value)}")


def _save_pair(dataset: str, image_id: str, image: Image.Image, mask: Image.Image, site: str, split_hint: str | None) -> dict:
    folder = PREPARED_ROOT / dataset
    image_dir = folder / "images"
    mask_dir = folder / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    image_id = re.sub(r"[^A-Za-z0-9_.-]", "_", image_id)
    image_path = image_dir / f"{image_id}.jpg"
    mask_path = mask_dir / f"{image_id}.png"
    image.convert("RGB").save(image_path, quality=90, optimize=False)
    mask.convert("L").save(mask_path)
    mask_array = np.asarray(mask.convert("L")) > 0
    return {
        "dataset": dataset,
        "image_id": image_id,
        "group_id": image_id,
        "site": site,
        "split_hint": split_hint or "",
        "image_path": str(image_path),
        "mask_path": str(mask_path),
        "sha1": sha1_file(image_path),
        "phash": phash_file(image_path),
        "height": str(image.height),
        "width": str(image.width),
        "mask_fraction": str(float(mask_array.mean())),
    }


def _row_from_paths(dataset: str, image_id: str, image_path: Path, mask_path: Path, site: str, split_hint: str | None) -> dict:
    with Image.open(image_path) as image:
        height, width = image.height, image.width
    with Image.open(mask_path) as mask:
        mask_fraction = float((np.asarray(mask.convert("L")) > 0).mean())
    return {
        "dataset": dataset,
        "image_id": re.sub(r"[^A-Za-z0-9_.-]", "_", image_id),
        "group_id": re.sub(r"[^A-Za-z0-9_.-]", "_", image_id),
        "site": site,
        "split_hint": split_hint or "",
        "image_path": str(image_path),
        "mask_path": str(mask_path),
        "sha1": sha1_file(image_path),
        "phash": phash_file(image_path),
        "height": str(height),
        "width": str(width),
        "mask_fraction": str(mask_fraction),
    }


def extract_kvasir() -> list[dict]:
    import pandas as pd

    rows = []
    for parquet in sorted((DATA_ROOT / "kvasir" / "data").glob("*.parquet")):
        frame = pd.read_parquet(parquet)
        columns = list(frame.columns)
        image_col = next((c for c in columns if c.lower() in {"image", "img", "images"}), columns[0])
        mask_col = next((c for c in columns if "mask" in c.lower()), None)
        if mask_col is None:
            mask_col = next((c for c in columns if c.lower() in {"annotation", "segmentation", "groundtruth"}), None)
        if mask_col is None:
            mask_col = next((c for c in columns if c != image_col and isinstance(frame.iloc[0][c], (dict, bytes, bytearray))), columns[1])
        for index, record in frame.iterrows():
            image = _as_image(record[image_col])
            mask = _as_image(record[mask_col])
            rows.append(_save_pair("kvasir", image_id_from_row(record.to_dict()) + f"_{index}", image, mask, "kvasir", ""))
    if len(rows) != 1000:
        raise RuntimeError(f"Kvasir audit found {len(rows)} pairs instead of 1000")
    return rows


def _candidate_masks(image: Path) -> list[Path]:
    stem = image.stem
    candidates = [
        image.with_name(f"{stem}_segmentation.png"),
        image.with_name(f"{stem}_mask.png"),
        image.with_suffix(".png"),
    ]
    input_name = image.parent.name
    if "Input" in input_name:
        base = input_name.replace("-2_", "_").replace("_Input", "")
        candidates.extend(
            [
                image.parent.parent / f"{base}_GroundTruth" / f"{stem}.png",
                image.parent.parent / f"{base}_GroundTruth" / f"{stem}_segmentation.png",
            ]
        )
    for parent in image.parents:
        for dirname in ("GroundTruth", "Training_GroundTruth", "Validation_GroundTruth", "Test_GroundTruth"):
            candidates.extend([parent / dirname / f"{stem}.png", parent / dirname / f"{stem}_segmentation.png"])
    return candidates


def extract_isic() -> list[dict]:
    root = DATA_ROOT / "isic2018"
    if not root.exists():
        root = DATA_ROOT / "raw"
    rows = []
    for image in sorted(root.rglob("*.jpg")) + sorted(root.rglob("*.JPG")):
        mask = next((path for path in _candidate_masks(image) if path.exists()), None)
        if mask is None:
            continue
        lower = str(image).lower()
        hint = "test" if "test" in lower else "validation" if "valid" in lower else "train"
        rows.append(_row_from_paths("isic", image.stem, image, mask, "isic", hint))
    if not rows:
        raise RuntimeError(f"No ISIC image-mask pairs found under {root}")
    return rows


def extract_cxr() -> list[dict]:
    root = DATA_ROOT / "cxr"
    rows = []
    seen = set()
    masks = sorted(root.rglob("*_mask.png")) + sorted(root.rglob("*_mask.PNG"))
    for mask in masks:
        base = re.sub(r"_mask$", "", mask.stem, flags=re.IGNORECASE)
        if base in seen:
            continue
        candidates = [mask.with_name(base + suffix) for suffix in (".png", ".jpg", ".jpeg", ".PNG", ".JPG")]
        candidates.extend(
            [
                parent / directory / (base + suffix)
                for parent in mask.parents
                for directory in ("CXR_png", "images", "input")
                for suffix in (".png", ".jpg", ".jpeg", ".PNG", ".JPG")
            ]
        )
        candidates.extend(path for path in root.rglob(f"{base}.*") if path.stem == base)
        image = next((path for path in candidates if path.exists()), None)
        if image is None:
            continue
        seen.add(base)
        site = "montgomery" if "mcu" in base.lower() or "montgomery" in str(image).lower() else "shenzhen"
        rows.append(_row_from_paths("chest", base, image, mask, site, ""))
    if not rows:
        raise RuntimeError(f"No chest image-mask pairs found under {root}")
    return rows


def _split_key(row: dict) -> float:
    return int(row["sha1"][:12], 16) / float(16**12)


def assign_splits(rows: list[dict]) -> None:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        hint = row.get("split_hint", "").lower()
        if row["dataset"] == "isic" and hint in {"train", "validation", "test"}:
            row["split"] = "val" if hint == "validation" else hint
            continue
        key = (row["dataset"], row["site"] if row["dataset"] == "chest" else "all")
        grouped.setdefault(key, []).append(row)
    for values in grouped.values():
        for row in sorted(values, key=_split_key):
            point = _split_key(row)
            row["split"] = "train" if point < 0.70 else "val" if point < 0.85 else "test"


def _cache_one(row: dict, size: int = 512) -> None:
    image = Image.open(row["image_path"]).convert("RGB")
    mask = Image.open(row["mask_path"]).convert("L")
    scale = min(size / image.width, size / image.height)
    width = max(1, round(image.width * scale))
    height = max(1, round(image.height * scale))
    left = (size - width) // 2
    top = (size - height) // 2
    image_array = np.zeros((size, size, 3), dtype=np.uint8)
    mask_array = np.zeros((size, size), dtype=np.uint8)
    image_array[top : top + height, left : left + width] = np.asarray(image.resize((width, height), Image.Resampling.BILINEAR))
    mask_array[top : top + height, left : left + width] = (np.asarray(mask.resize((width, height), Image.Resampling.NEAREST)) > 0).astype(np.uint8)
    cache_path = PREPARED_ROOT / row["dataset"] / "cache" / f"{row['image_id']}.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        row["cache_path"] = str(cache_path)
        return
    np.savez_compressed(cache_path, image=image_array, mask=mask_array, orig_h=image.height, orig_w=image.width, top=top, left=left, height=height, width=width)
    row["cache_path"] = str(cache_path)


def prepare_all() -> dict:
    all_rows = []
    for extractor in (extract_kvasir, extract_isic, extract_cxr):
        all_rows.extend(extractor())
    assign_splits(all_rows)
    for row in all_rows:
        _cache_one(row)
    fieldnames = ["dataset", "image_id", "group_id", "site", "split", "sha1", "phash", "image_path", "mask_path", "cache_path", "height", "width", "mask_fraction"]
    write_csv(MANIFEST_DIR / "split_manifest.csv", all_rows, fieldnames)
    label_fields = fieldnames + ["label_fraction", "seed"]
    for dataset in ("kvasir", "isic", "chest"):
        train = [row for row in all_rows if row["dataset"] == dataset and row["split"] == "train"]
        for seed in (17, 29, 43):
            ordered = sorted(train, key=lambda row: sha1_file_text(f"{row['image_id']}::{seed}"))
            for fraction in (5, 10, 25, 50, 100):
                count = max(1, math.ceil(len(ordered) * fraction / 100))
                selected = {row["image_id"] for row in ordered[:count]}
                output = []
                for row in all_rows:
                    if row["dataset"] == dataset and (row["split"] != "train" or row["image_id"] in selected):
                        copy = dict(row)
                        copy["label_fraction"] = str(fraction)
                        copy["seed"] = str(seed)
                        output.append(copy)
                write_csv(MANIFEST_DIR / f"labels_{dataset}_{fraction}_seed{seed}.csv", output, label_fields)
    return {"rows": len(all_rows), "datasets": {name: sum(row["dataset"] == name for row in all_rows) for name in ("kvasir", "isic", "chest")}}


def sha1_file_text(value: str) -> str:
    import hashlib

    return hashlib.sha1(value.encode()).hexdigest()


def load_manifest(dataset: str | None = None, split: str | None = None, label_fraction: int | None = None, seed: int | None = None) -> list[dict]:
    if label_fraction is not None and seed is not None and dataset:
        rows = __import__("csv").DictReader((MANIFEST_DIR / f"labels_{dataset}_{label_fraction}_seed{seed}.csv").open())
        values = list(rows)
    else:
        from .common import read_csv

        values = read_csv(MANIFEST_DIR / "split_manifest.csv")
    if dataset and dataset != "all":
        values = [row for row in values if row["dataset"] == dataset]
    if split:
        values = [row for row in values if row["split"] == split]
    return values


def load_cache(row: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    data = np.load(row["cache_path"])
    meta = {key: int(data[key]) for key in ("orig_h", "orig_w", "top", "left", "height", "width")}
    return data["image"], data["mask"], meta


def restore_prediction(prediction: np.ndarray, meta: dict) -> np.ndarray:
    crop = prediction[meta["top"] : meta["top"] + meta["height"], meta["left"] : meta["left"] + meta["width"]]
    return np.asarray(Image.fromarray((crop > 0).astype(np.uint8) * 255).resize((meta["orig_w"], meta["orig_h"]), Image.Resampling.NEAREST)) > 0

