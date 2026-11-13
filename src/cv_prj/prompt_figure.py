"""Prompt comparison figure for frozen and adapted SAM at full labels.

Reads results/aggregate/main_table.csv and draws one panel per dataset. Each panel
groups mean Dice by prompt type (box, noisy box, point) with frozen SAM and adapted
SAM side by side. Drawn at print size for an IEEE figure* so text matches the paper.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .common import REPO_ROOT

DATASETS = [("kvasir", "Kvasir-SEG"), ("isic", "ISIC 2018"), ("chest", "Chest X-ray")]
PROMPTS = [("box", "Box"), ("noisy_box", "Noisy box"), ("point", "Point")]
SERIES = [("sam_frozen", "0", "SAM frozen", "#2a78d6"), ("sam_adapted", "100", "SAM adapted", "#eb6834")]


def load(path: Path) -> dict[tuple[str, str, str, str], float]:
    values = {}
    with path.open() as handle:
        for row in csv.DictReader(handle):
            values[(row["dataset"], row["model"], row["label_fraction"], row["prompt"])] = float(row["dice_mean"])
    return values


def draw(values: dict, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"], "font.size": 8})
    figure, axes = plt.subplots(1, len(DATASETS), figsize=(7.16, 1.9), sharey=True)
    x = np.arange(len(PROMPTS))
    width = 0.36
    for axis, (dataset, name) in zip(axes, DATASETS):
        for index, (model, fraction, label, color) in enumerate(SERIES):
            heights = [values[(dataset, model, fraction, prompt)] for prompt, _ in PROMPTS]
            positions = x + (index - 0.5) * (width + 0.02)
            bars = axis.bar(positions, heights, width, color=color, label=label, zorder=2)
            for bar, height in zip(bars, heights):
                axis.text(bar.get_x() + bar.get_width() / 2, height + 0.012, f"{height:.2f}", ha="center", va="bottom", fontsize=6.5, color="#333333")
        axis.set_title(name, fontsize=8, pad=3)
        axis.set_xticks(x, [label for _, label in PROMPTS])
        axis.set_ylim(0, 1.08)
        axis.grid(axis="y", color="#e2e2e2", linewidth=0.5, zorder=0)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(length=2, labelsize=7.5)
    axes[0].set_ylabel("Mean Dice", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    figure.tight_layout(pad=0.2, w_pad=0.8, rect=(0, 0, 1, 0.88))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", default=str(REPO_ROOT / "results/aggregate/main_table.csv"))
    parser.add_argument("--out", default=str(REPO_ROOT / "report/figures/prompt_comparison"))
    args = parser.parse_args()
    draw(load(Path(args.table)), Path(args.out))


if __name__ == "__main__":
    main()
