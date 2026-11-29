"""Single-column paper figures drawn from results/aggregate/main_table.csv.

All figures are drawn at the printed width of one IEEE column (3.5 in) with serif
fonts, so the text matches the paper and nothing is rescaled.

- label_curves: Dice against the labeled fraction for each method and dataset.
- prompt_comparison: frozen and adapted SAM with box, noisy box and point prompts.
- prompt_noise: frozen SAM Dice against box jitter.

Colors follow a fixed identity per method across every figure. Each series also
has its own marker so identity never depends on color alone.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .common import REPO_ROOT

WIDTH = 3.5
FONT = 8
DATASETS = [("kvasir", "Kvasir-SEG"), ("isic", "ISIC 2018"), ("chest", "Chest X-ray")]
METHODS = {
    "sam_frozen": ("SAM frozen", "#2a78d6", "s"),
    "sam_adapted": ("SAM adapted", "#eb6834", "o"),
    "unet_scratch": ("U-Net scratch", "#1baf7a", "^"),
    "unet_pretrained": ("U-Net ImageNet", "#eda100", "D"),
    "unet_random": ("U-Net ResNet-34 random", "#8a63d2", "v"),
}
FRACTIONS = [0, 5, 10, 25, 50, 100]


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": FONT,
        "axes.titlesize": FONT,
        "axes.labelsize": FONT,
        "xtick.labelsize": FONT - 1,
        "ytick.labelsize": FONT - 1,
        "legend.fontsize": FONT,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return plt


def _grid(axis):
    axis.grid(axis="y", color="#e2e2e2", linewidth=0.5, zorder=0)
    axis.tick_params(length=2, pad=1.5)


def _save(figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
    figure.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.01)


def load(path: Path) -> dict[tuple[str, str, int, str], float]:
    values = {}
    with path.open() as handle:
        for row in csv.DictReader(handle):
            values[(row["dataset"], row["model"], int(row["label_fraction"]), row["prompt"])] = float(row["dice_mean"])
    return values


def label_curves(values: dict, output: Path) -> None:
    plt = _style()
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.15))
    positions = {fraction: index for index, fraction in enumerate(FRACTIONS)}
    for axis, (dataset, name) in zip(axes, DATASETS):
        for model, (label, color, marker) in METHODS.items():
            if model == "sam_frozen":
                y = values[(dataset, model, 0, "noisy_box")]
                axis.plot([positions[0]], [y], marker=marker, markersize=3.5, color=color, linestyle="none", label=label, zorder=3)
                continue
            prompt = "noisy_box" if model == "sam_adapted" else "none"
            xs = [positions[f] for f in FRACTIONS[1:]]
            ys = [values[(dataset, model, f, prompt)] for f in FRACTIONS[1:]]
            axis.plot(xs, ys, marker=marker, markersize=3, linewidth=1.0, color=color, label=label, zorder=3)
        axis.set_title(name, pad=2)
        axis.set_xticks(range(len(FRACTIONS)), [str(f) for f in FRACTIONS])
        _grid(axis)
    axes[0].set_ylabel("Mean Dice")
    figure.supxlabel("Labeled training images (%)", fontsize=FONT, y=0.02)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.0)
    figure.tight_layout(pad=0.1, w_pad=0.4, rect=(0, 0.03, 1, 0.8))
    _save(figure, output)
    plt.close(figure)


def prompt_comparison(values: dict, output: Path) -> None:
    import numpy as np

    plt = _style()
    prompts = [("box", "Box"), ("noisy_box", "Noisy\nbox"), ("point", "Point")]
    series = [("sam_frozen", 0), ("sam_adapted", 100)]
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.9), sharey=True)
    x = np.arange(len(prompts))
    width = 0.38
    for axis, (dataset, name) in zip(axes, DATASETS):
        for index, (model, fraction) in enumerate(series):
            label, color, _ = METHODS[model]
            heights = [values[(dataset, model, fraction, prompt)] for prompt, _ in prompts]
            axis.bar(x + (index - 0.5) * (width + 0.03), heights, width, color=color, label=label, zorder=2)
        axis.set_title(name, pad=2)
        axis.set_xticks(x, [text for _, text in prompts])
        axis.set_ylim(0, 1.0)
        _grid(axis)
    axes[0].set_ylabel("Mean Dice")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.2)
    figure.tight_layout(pad=0.1, w_pad=0.3, rect=(0, 0, 1, 0.88))
    _save(figure, output)
    plt.close(figure)


def prompt_noise(values: dict, output: Path) -> None:
    plt = _style()
    jitters = [0, 5, 10, 20]
    # Datasets get their own hues (palette slots 5 to 7) so they never reuse a method color.
    styles = {"kvasir": ("#e87ba4", "o"), "isic": ("#008300", "s"), "chest": ("#6250d6", "^")}
    figure, axis = plt.subplots(figsize=(WIDTH, 1.6))
    for dataset, name in DATASETS:
        color, marker = styles[dataset]
        ys = [values[(dataset, "sam_noise", 0, f"jitter_{j}")] for j in jitters]
        axis.plot(jitters, ys, marker=marker, markersize=3.5, linewidth=1.0, color=color, label=name, zorder=3)
    axis.set_xticks(jitters)
    axis.set_xlabel("Box jitter per side (%)")
    axis.set_ylabel("Mean Dice")
    _grid(axis)
    axis.legend(frameon=False, loc="lower left", handlelength=1.6)
    figure.tight_layout(pad=0.1)
    _save(figure, output)
    plt.close(figure)


def failure_rates(path: Path, output: Path) -> None:
    """Share of test images with Dice <= 0.20 or an empty prediction, per method."""
    import numpy as np

    plt = _style()
    with path.open() as handle:
        rows = {(row["dataset"], row["model"]): row for row in csv.DictReader(handle)}
    order = ["unet_scratch", "unet_pretrained", "sam_frozen", "sam_adapted"]
    figure, axis = plt.subplots(figsize=(WIDTH, 1.75))
    x = np.arange(len(DATASETS))
    width = 0.19
    for index, model in enumerate(order):
        label, color, _ = METHODS[model]
        rates = []
        for dataset, _ in DATASETS:
            row = rows[(dataset, model)]
            rates.append(100 * int(row["n_fail"]) / int(row["n_test"]))
        positions = x + (index - 1.5) * (width + 0.02)
        axis.bar(positions, rates, width, color=color, label=label, zorder=2)
        for position, (dataset, _), rate in zip(positions, DATASETS, rates):
            count = rows[(dataset, model)]["n_fail"]
            axis.text(position, rate + 0.12, count, ha="center", va="bottom", fontsize=FONT - 1.5, color="#333333")
    axis.set_xticks(x, [name for _, name in DATASETS])
    axis.set_ylabel("Failed test images (%)")
    axis.set_ylim(0, 5.4)
    _grid(axis)
    axis.legend(frameon=False, ncol=2, loc="upper right", handlelength=1.2, columnspacing=0.8)
    figure.tight_layout(pad=0.1)
    _save(figure, output)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", default=str(REPO_ROOT / "results/aggregate/main_table.csv"))
    parser.add_argument("--out", default=str(REPO_ROOT / "report/figures"))
    args = parser.parse_args()
    values = load(Path(args.table))
    out = Path(args.out)
    label_curves(values, out / "label_curves")
    prompt_comparison(values, out / "prompt_comparison")
    prompt_noise(values, out / "prompt_noise")
    failure_rates(REPO_ROOT / "results/aggregate/inference/failure_rates.csv", out / "failure_rates")


if __name__ == "__main__":
    main()
