"""Paired inference figures for the main results table.

Each figure has one row per dataset and one
column per full-label track. Every column shows the same test image. The image is
chosen by a fixed rule before any visual inspection.

- representative: the common test image whose mean Dice over the four model tracks is closest
  to the dataset median of that mean.
- hard: the common test image with the lowest mean Dice. Ties go to the image with
  more empty predictions, then to the smaller image_id.

GT contour is cyan, prediction contour is red. SAM boxes are yellow dashed. Positive
points are green and negative points are magenta. Prompts are recomputed with the
same rule as evaluation, prompt_from_mask(target, kind, 17 + test_index, 0.10).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image

from .common import DATASETS, RUN_ROOT, safe_name
from .data import load_manifest
from .models import prompt_from_mask

SEED = 17
TRACKS = [
    ("US__{d}__f100__pnone__s17", "U-Net scratch", None),
    ("UP__{d}__f100__pnone__s17", "U-Net ImageNet", None),
    ("S0__{d}__f0__pnoisy_box__s17", "SAM frozen", "noisy_box"),
    ("S1__{d}__f100__pnoisy_box__s17", "SAM adapted", "noisy_box"),
]
# Empty predictions have no boundary. They get the worst normalized HD95 (the image
# diagonal, 1.0) so that every mean uses the full test set.
EMPTY_HD95 = 1.0
MAX_SIDE = 384


def _test_dice(run_id: str) -> dict[str, float]:
    path = RUN_ROOT / "results" / run_id / "metrics_per_image.csv"
    values = {}
    with path.open() as handle:
        for row in csv.DictReader(handle):
            if row.get("split", "test") == "test":
                values[row["image_id"]] = float(row["dice"])
    return values


def _prediction(run_id: str, image_id: str) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(RUN_ROOT / "results" / run_id / "predictions" / f"{safe_name(image_id)}.npz")
    return data["prediction"].astype(bool), data["target"].astype(bool)


def select(dataset: str) -> dict:
    runs = [pattern.format(d=dataset) for pattern, _, _ in TRACKS]
    tables = [_test_dice(run_id) for run_id in runs]
    common = sorted(set.intersection(*(set(table) for table in tables)))
    mean = {image_id: float(np.mean([table[image_id] for table in tables])) for image_id in common}
    median = float(np.median(list(mean.values())))
    representative = min(common, key=lambda image_id: (abs(mean[image_id] - median), image_id))

    def empties(image_id: str) -> int:
        return sum(int(not _prediction(run_id, image_id)[0].any()) for run_id in runs)

    lowest = min(mean.values())
    tied = [image_id for image_id in common if mean[image_id] <= lowest + 1e-12]
    hard = sorted(tied, key=lambda image_id: (-empties(image_id), image_id))[0]
    return {
        "dataset": dataset,
        "n_common": len(common),
        "median_mean_dice": median,
        "representative": {"image_id": representative, "mean_dice": mean[representative]},
        "hard": {"image_id": hard, "mean_dice": mean[hard], "empty_predictions": empties(hard)},
    }


def _resize(array: np.ndarray, scale: float, nearest: bool) -> np.ndarray:
    height, width = array.shape[:2]
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    mode = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    if array.dtype == bool:
        return np.asarray(Image.fromarray(array.astype(np.uint8) * 255).resize(size, mode)) > 127
    return np.asarray(Image.fromarray(array).resize(size, mode))


def draw(kind: str, selections: list[dict], output: Path, single_column: bool = False) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    # Draw at the printed size of an IEEE two-column figure* (7.16 in) so text is not
    # shrunk when placed with width=\textwidth. Serif fonts match the paper body.
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times",
                "Nimbus Roman",
                "STIXGeneral",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "stix",
        }
    )
    columns = ["Ground truth"] + [label for _, label, _ in TRACKS]
    # A single-column IEEE figure is 3.5 in wide. Titles wrap to two lines there.
    size = (3.5, 2.55) if single_column else (5.4, 3.0)
    title_size, dice_size = (7, 6.5) if single_column else (8, 7.5)
    if single_column:
        columns = [column.replace(" ", "\n", 1) for column in columns]
    figure, axes = plt.subplots(len(DATASETS), len(columns), figsize=size)
    for row_index, ((dataset, name), selection) in enumerate(zip(DATASETS, selections)):
        image_id = selection[kind]["image_id"]
        test_rows = load_manifest(dataset, "test")
        test_index = next(
            index for index, row in enumerate(test_rows) if row["image_id"] == image_id
        )
        manifest_row = test_rows[test_index]
        image = np.asarray(Image.open(manifest_row["image_path"]).convert("RGB"))
        scale = min(1.0, MAX_SIDE / max(image.shape[:2]))
        small = _resize(image, scale, nearest=False)
        dice_tables = {
            pattern.format(d=dataset): _test_dice(pattern.format(d=dataset))
            for pattern, _, _ in TRACKS
        }
        for column_index, column in enumerate(columns):
            axis = axes[row_index, column_index]
            axis.imshow(small)
            axis.set_xticks([])
            axis.set_yticks([])
            if column_index == 0:
                _, target = _prediction(TRACKS[0][0].format(d=dataset), image_id)
                axis.contour(
                    _resize(target, scale, True), levels=[0.5], colors="cyan", linewidths=0.6
                )
                axis.set_ylabel(name, fontsize=title_size)
            else:
                pattern, label, prompt_kind = TRACKS[column_index - 1]
                run_id = pattern.format(d=dataset)
                prediction, target = _prediction(run_id, image_id)
                axis.contour(
                    _resize(target, scale, True), levels=[0.5], colors="cyan", linewidths=0.6
                )
                if prediction.any():
                    axis.contour(
                        _resize(prediction, scale, True), levels=[0.5], colors="red", linewidths=0.6
                    )
                if prompt_kind is not None:
                    prompt = prompt_from_mask(target, prompt_kind, SEED + test_index, 0.10)
                    if "box" in prompt:
                        x0, y0, x1, y1 = (float(v) * scale for v in prompt["box"])
                        axis.add_patch(
                            Rectangle(
                                (x0, y0),
                                x1 - x0,
                                y1 - y0,
                                fill=False,
                                edgecolor="yellow",
                                linestyle="--",
                                linewidth=0.6,
                            )
                        )
                    else:
                        for (x, y), positive in zip(prompt["points"], prompt["labels"]):
                            axis.plot(
                                x * scale,
                                y * scale,
                                marker="o",
                                markersize=2.5,
                                markeredgecolor="black",
                                markeredgewidth=0.3,
                                color="lime" if positive else "magenta",
                            )
                axis.set_xlabel(
                    f"Dice {dice_tables[run_id][image_id]:.3f}", fontsize=dice_size, labelpad=1
                )
            # Keep every panel on the image extent so prompts near the border do not widen the axes.
            axis.set_xlim(-0.5, small.shape[1] - 0.5)
            axis.set_ylim(small.shape[0] - 0.5, -0.5)
            if row_index == 0:
                axis.set_title(column, fontsize=title_size, pad=2)
    figure.tight_layout(pad=0.1, w_pad=0.1, h_pad=0.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(figure)


def compact_table() -> list[dict]:
    rows = []
    for dataset, _ in DATASETS:
        for pattern, label, prompt in TRACKS:
            run_id = pattern.format(d=dataset)
            with (RUN_ROOT / "results" / run_id / "metrics_per_image.csv").open() as handle:
                values = [
                    row for row in csv.DictReader(handle) if row.get("split", "test") == "test"
                ]
            hd95 = []
            empty = 0
            for row in values:
                value = float(row["hd95_norm"])
                if float(row.get("pred_empty", 0) or 0) > 0 or not np.isfinite(value):
                    empty += 1
                    value = EMPTY_HD95
                hd95.append(value)
            rows.append(
                {
                    "dataset": dataset,
                    "method": label,
                    "prompt": prompt or "none",
                    "run_id": run_id,
                    "n_test": len(values),
                    "n_empty": empty,
                    "dice": float(np.mean([float(row["dice"]) for row in values])),
                    "iou": float(np.mean([float(row["iou"]) for row in values])),
                    "hd95_norm": float(np.mean(hd95)),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(RUN_ROOT / "aggregate" / "inference"))
    args = parser.parse_args()
    out = Path(args.out)
    selections = [select(dataset) for dataset, _ in DATASETS]
    out.mkdir(parents=True, exist_ok=True)
    table = compact_table()
    with (out / "main_table_compact.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (out / "inference_selection.json").write_text(json.dumps(selections, indent=2))
    draw("representative", selections, out / "inference_representative", single_column=True)
    draw("hard", selections, out / "inference_hard", single_column=True)
    logger.info(json.dumps(selections, indent=2))


if __name__ == "__main__":
    main()
