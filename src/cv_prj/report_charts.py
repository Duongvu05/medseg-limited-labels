"""Publication charts for the report.

Most charts are drawn at the printed width of one IEEE column (3.5 in) with serif fonts,
so the text matches the paper and nothing is rescaled. Each method keeps one colour and
marker in every figure, so identity never depends on colour alone.
The workload chart keeps three horizontal panels within one IEEE column.

- prompt_noise: frozen SAM Dice against box jitter.
- main_dice: full-label Dice for the automatic and prompt-guided methods.
- efficiency: Dice against the labeled fraction, U-Net panel above SAM panel.
- pretraining_gap: ImageNet minus random initialisation of the same ResNet-34 U-Net.
- auto_pipeline: U-Net mask to box to frozen SAM against the plain U-Net.
- partial_prompt: prompt only the most uncertain images, with a random control.
- workload: masks, prompted images and automatic inferences per strategy.

The UR run for chest and ISIC at 5 percent uses the long run (patience 100) that was
stopped by hand. The numbers come from results/aggregate/ur/ur_5pct_convergence.csv.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .common import DATASETS, REPO_ROOT

FRACTIONS = [5, 10, 25, 50, 100]

RESULTS = REPO_ROOT / "results"
RUNS = RESULTS / "runs"
WIDTH = 3.5
FONT = 8
METHODS = {
    "sam_frozen": ("SAM frozen", "#2a78d6", "s"),
    "sam_adapted": ("SAM adapted", "#eb6834", "o"),
    "unet_scratch": ("U-Net scratch", "#1baf7a", "^"),
    "unet_pretrained": ("U-Net ImageNet", "#eda100", "D"),
    "unet_random": ("U-Net ResNet-34 random", "#8a63d2", "v"),
}
DATASET_STYLE = {"kvasir": ("#e87ba4", "o"), "isic": ("#008300", "s"), "chest": ("#6250d6", "^")}
BLUE, RED, GREY = "#2a78d6", "#d62728", "#7a7a7a"


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
            "font.size": FONT,
            "axes.titlesize": FONT,
            "axes.labelsize": FONT,
            "xtick.labelsize": FONT - 1,
            "ytick.labelsize": FONT - 1,
            "legend.fontsize": FONT,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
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
            values[(row["dataset"], row["model"], int(row["label_fraction"]), row["prompt"])] = (
                float(row["dice_mean"])
            )
    return values


def _read(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def unet_values(values: dict) -> dict[tuple[str, str, int], float]:
    """Dice for the matched UP and UR models at every label fraction."""
    out = {}
    for dataset, _ in DATASETS:
        for fraction in FRACTIONS:
            out[(dataset, "unet_pretrained", fraction)] = values[
                (dataset, "unet_pretrained", fraction, "none")
            ]
            summary = json.loads(
                (RUNS / f"UR__{dataset}__f{fraction}__pnone__s17" / "summary.json").read_text()
            )
            out[(dataset, "unet_random", fraction)] = float(summary["dice_mean"])
    for row in _read(RESULTS / "aggregate/ur/ur_5pct_convergence.csv"):
        out[(row["dataset"], "unet_random", 5)] = float(row["long_run_test_dice"])
    return out


def main_dice(values: dict, unet: dict, output: Path) -> None:
    plt = _style()
    series = [
        (
            "U-Net ResNet-34 random",
            METHODS["unet_random"][1],
            False,
            lambda d: unet[(d, "unet_random", 100)],
        ),
        (
            "U-Net ResNet-34 ImageNet",
            METHODS["unet_pretrained"][1],
            False,
            lambda d: unet[(d, "unet_pretrained", 100)],
        ),
        (
            "SAM frozen, noisy box",
            METHODS["sam_frozen"][1],
            True,
            lambda d: values[(d, "sam_frozen", 0, "noisy_box")],
        ),
        (
            "SAM adapted, noisy box",
            METHODS["sam_adapted"][1],
            True,
            lambda d: values[(d, "sam_adapted", 100, "noisy_box")],
        ),
    ]
    figure, axis = plt.subplots(figsize=(WIDTH, 2.35))
    x = np.arange(len(DATASETS))
    width = 0.155
    for index, (label, color, prompted, getter) in enumerate(series):
        heights = [getter(dataset) for dataset, _ in DATASETS]
        positions = x + (index - (len(series) - 1) / 2) * (width + 0.01)
        axis.bar(
            positions,
            heights,
            width,
            color=color,
            hatch="///" if prompted else None,
            edgecolor="black",
            linewidth=0.4,
            label=label,
            zorder=2,
        )
    axis.set_xticks(x, [name for _, name in DATASETS])
    axis.set_ylim(0.6, 1.0)
    axis.set_ylabel("Mean Dice")
    _grid(axis)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=1.2,
        columnspacing=0.9,
        fontsize=FONT - 1,
    )
    figure.tight_layout(pad=0.1, rect=(0, 0, 1, 0.80))
    _save(figure, output)
    plt.close(figure)


def efficiency(values: dict, unet: dict, output: Path) -> None:
    plt = _style()
    figure, (top, bottom) = plt.subplots(1, 2, figsize=(WIDTH, 1.9))
    xs = list(range(len(FRACTIONS)))
    frozen_x = -1.3
    for dataset, name in DATASETS:
        color, marker = DATASET_STYLE[dataset]
        top.plot(
            xs,
            [unet[(dataset, "unet_pretrained", f)] for f in FRACTIONS],
            marker=marker,
            markersize=3,
            linewidth=1.0,
            color=color,
            label=f"{name}, ImageNet",
            zorder=3,
        )
        top.plot(
            xs,
            [unet[(dataset, "unet_random", f)] for f in FRACTIONS],
            marker=marker,
            markersize=3,
            linewidth=1.0,
            color=color,
            linestyle="--",
            markerfacecolor="white",
            label=f"{name}, random",
            zorder=3,
        )
        bottom.plot(
            xs,
            [values[(dataset, "sam_adapted", f, "noisy_box")] for f in FRACTIONS],
            marker=marker,
            markersize=3,
            linewidth=1.0,
            color=color,
            label=f"{name}, adapted",
            zorder=3,
        )
        bottom.scatter(
            [frozen_x],
            [values[(dataset, "sam_frozen", 0, "noisy_box")]],
            marker="s",
            s=14,
            color=color,
            edgecolor="black",
            linewidth=0.5,
            label=f"{name}, frozen (0 masks)",
            zorder=4,
        )
    small = FONT - 1.5
    top.set_title("(a) Automatic\nsolid UP, dashed UR", pad=2, fontsize=small)
    bottom.set_title("(b) Prompt-guided\nline adapted, square frozen", pad=2, fontsize=small)
    top.set_xticks(xs, [str(f) for f in FRACTIONS])
    bottom.set_xticks([frozen_x, *xs], ["0\n(frozen)", *[str(f) for f in FRACTIONS]])
    bottom.axvline(-0.6, color="#999999", linewidth=0.6, linestyle=":", zorder=1)
    bottom.set_xlim(-1.8, len(FRACTIONS) - 0.6)
    top.set_xlim(-0.4, len(FRACTIONS) - 0.6)
    for axis in (top, bottom):
        axis.tick_params(axis="x", labelsize=FONT - 2.5)
        _grid(axis)
    top.set_ylabel("Mean Dice")
    figure.supxlabel("Labeled training images (%)", fontsize=FONT, y=0.0)
    top.set_ylim(0.4, 1.0)
    bottom.set_ylim(0.7, 1.0)
    from matplotlib.lines import Line2D

    keys = [
        Line2D(
            [0],
            [0],
            color=DATASET_STYLE[d][0],
            marker=DATASET_STYLE[d][1],
            markersize=3,
            linewidth=1.0,
            label=name,
        )
        for d, name in DATASETS
    ]
    figure.legend(
        handles=keys,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=1.6,
        columnspacing=1.0,
        fontsize=FONT - 1,
    )
    figure.tight_layout(pad=0.2, w_pad=0.6, rect=(0, 0.04, 1, 0.9))
    _save(figure, output)
    plt.close(figure)


def pretraining_gap(unet: dict, output: Path) -> None:
    plt = _style()
    figure, axis = plt.subplots(figsize=(WIDTH, 1.85))
    xs = list(range(len(FRACTIONS)))
    for dataset, _ in DATASETS:
        color, marker = DATASET_STYLE[dataset]
        axis.plot(
            xs,
            [
                unet[(dataset, "unet_pretrained", f)] - unet[(dataset, "unet_random", f)]
                for f in FRACTIONS
            ],
            marker=marker,
            markersize=3,
            linewidth=1.0,
            color=color,
            zorder=3,
        )
    axis.axhline(0, color="#444444", linewidth=0.6, zorder=1)
    axis.set_xticks(xs, [str(f) for f in FRACTIONS])
    axis.set_xlabel("Labeled training images (%)")
    axis.set_ylabel("Dice gain (UP \u2212 UR)")
    _grid(axis)
    from matplotlib.lines import Line2D

    dataset_keys = [
        Line2D(
            [0],
            [0],
            color=DATASET_STYLE[d][0],
            marker=DATASET_STYLE[d][1],
            markersize=3,
            linewidth=1.0,
            label=short,
        )
        for d, short in (("kvasir", "Kvasir"), ("isic", "ISIC"), ("chest", "Chest"))
    ]
    small = FONT - 1.5
    axis.legend(
        handles=dataset_keys,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=3,
        frameon=False,
        fontsize=small,
        handlelength=1.6,
        columnspacing=0.8,
        borderaxespad=0.2,
    )
    figure.tight_layout(pad=0.1)
    _save(figure, output)
    plt.close(figure)


def auto_pipeline(output: Path) -> None:
    plt = _style()
    rows = _read(RESULTS / "aggregate/budget/pipeline_table.csv")
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.0))
    xs = list(range(len(FRACTIONS)))
    for axis, (dataset, name) in zip(axes, DATASETS):
        selected = sorted(
            (r for r in rows if r["dataset"] == dataset), key=lambda r: int(r["label_fraction"])
        )
        series = [
            (
                "U-Net alone",
                [float(r["unet"]) for r in selected],
                METHODS["unet_pretrained"][1],
                "-",
                "D",
            ),
            (
                "U-Net box into frozen SAM",
                [float(r["unet_to_sam_box"]) for r in selected],
                RED,
                "-",
                "o",
            ),
            (
                "Reference box into frozen SAM",
                [float(r["gt_box_sam"]) for r in selected],
                METHODS["sam_frozen"][1],
                "--",
                None,
            ),
        ]
        for label, ys, color, style, marker in series:
            axis.plot(
                xs,
                ys,
                linestyle=style,
                marker=marker,
                markersize=3,
                linewidth=1.0,
                color=color,
                label=label,
                zorder=3,
            )
        axis.set_title(name, pad=2)
        axis.set_xticks(xs, [str(f) for f in FRACTIONS])
        axis.tick_params(axis="x", labelsize=FONT - 2)
        _grid(axis)
    axes[0].set_ylabel("Mean Dice")
    figure.supxlabel("Labeled training images (%)", fontsize=FONT, y=0.02)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=1.4,
        columnspacing=0.6,
        fontsize=FONT - 2,
    )
    figure.tight_layout(pad=0.1, w_pad=0.4, rect=(0, 0.04, 1, 0.9))
    _save(figure, output)
    plt.close(figure)


def partial_prompt(output: Path) -> None:
    plt = _style()
    rows = _read(RESULTS / "aggregate/budget/partial_prompt.csv")
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.0))
    for axis, (dataset, name) in zip(axes, DATASETS):
        for fraction, color in ((10, BLUE), (100, RED)):
            selected = [
                r for r in rows if r["dataset"] == dataset and int(r["label_fraction"]) == fraction
            ]
            share = [float(r["prompt_share"]) * 100 for r in selected]
            axis.plot(
                share,
                [float(r["entropy_selected"]) for r in selected],
                marker="o",
                markersize=2.5,
                linewidth=1.0,
                color=color,
                label=f"{fraction}% masks, uncertain first",
                zorder=3,
            )
            axis.plot(
                share,
                [float(r["random_expected"]) for r in selected],
                linestyle="--",
                linewidth=0.9,
                color=color,
                alpha=0.7,
                label=f"{fraction}% masks, random",
                zorder=2,
            )
        axis.set_title(name, pad=2)
        axis.set_xticks([0, 50, 100])
        _grid(axis)
    axes[0].set_ylabel("Mean Dice")
    figure.supxlabel("Test images given a box prompt (%)", fontsize=FONT, y=0.02)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=1.6,
        columnspacing=0.8,
        fontsize=FONT - 1.5,
    )
    figure.tight_layout(pad=0.1, w_pad=0.4, rect=(0, 0.04, 1, 0.82))
    _save(figure, output)
    plt.close(figure)


def workload(values: dict, output: Path, deploy: int = 1000) -> None:
    plt = _style()
    n_train = json.loads((RUNS / "n_train_masks.json").read_text())
    partial = {
        (r["dataset"], int(r["label_fraction"]), float(r["prompt_share"])): float(
            r["entropy_selected"]
        )
        for r in _read(RESULTS / "aggregate/budget/partial_prompt.csv")
    }
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.3), sharey=True)
    colors = {"masks": "#7a4f9a", "prompts": "#eb6834", "auto": "#2a9d8f"}
    labels = {
        "masks": "Training masks",
        "prompts": "Prompted images",
        "auto": "Automatic inferences",
    }
    dice_handle = None
    for axis, (dataset, name) in zip(axes, DATASETS):
        strategies = [
            ("SAM\nall", 0, deploy, 0, values[(dataset, "sam_frozen", 0, "noisy_box")]),
            ("U-Net\n10%", n_train[f"{dataset}_10"], 0, deploy, partial[(dataset, 10, 0.0)]),
            (
                "U-Net\n10%\n+25%",
                n_train[f"{dataset}_10"],
                deploy // 4,
                deploy - deploy // 4,
                partial[(dataset, 10, 0.25)],
            ),
            ("U-Net\n100%", n_train[f"{dataset}_100"], 0, deploy, partial[(dataset, 100, 0.0)]),
        ]
        x = np.arange(len(strategies))
        width = 0.26
        for offset, key in enumerate(("masks", "prompts", "auto")):
            counts = [s[1 + offset] for s in strategies]
            axis.bar(
                x + (offset - 1) * (width + 0.02),
                [max(c, 0.6) for c in counts],
                width,
                color=colors[key],
                label=labels[key],
                zorder=2,
                edgecolor="black",
                linewidth=0.4,
            )
        axis.set_yscale("log")
        axis.set_ylim(0.6, 8000)
        axis.set_yticks([1, 10, 100, 1000])
        axis.set_yticklabels(["1", "10", "100", "1000"])
        if dataset == DATASETS[0][0]:
            axis.set_ylabel("Images")
        axis.minorticks_off()
        axis.set_title(name, pad=2, fontsize=FONT - 1)
        axis.set_xticks(
            x,
            [s[0] for s in strategies],
            fontsize=FONT - 3,
        )
        _grid(axis)
        # Dice of each strategy on a second axis, opposite the image counts.
        twin = axis.twinx()
        (dice_handle,) = twin.plot(
            x,
            [s[4] for s in strategies],
            color="black",
            marker="D",
            markersize=2.8,
            linewidth=0.9,
            label="Dice",
            zorder=4,
        )
        twin.set_ylim(0.70, 1.0)
        if dataset == DATASETS[-1][0]:
            twin.set_yticks([0.7, 0.8, 0.9, 1.0])
            twin.spines["right"].set_visible(True)
            twin.tick_params(axis="y", labelsize=FONT - 1.5)
            twin.set_ylabel("Dice")
        else:
            # The Dice scale is shared, so only the last panel shows the right axis.
            twin.set_yticks([])
            twin.spines["right"].set_visible(False)
    handles, labs = axes[0].get_legend_handles_labels()
    if dice_handle is not None:
        handles.append(dice_handle)
        labs.append("Dice")
    figure.legend(
        handles,
        labs,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=1.0,
        columnspacing=0.6,
        fontsize=FONT - 1.5,
    )
    figure.tight_layout(pad=0.2, w_pad=0.5, rect=(0, 0, 1, 0.92))
    _save(figure, output)
    plt.close(figure)


def cross_site(output: Path) -> None:
    plt = _style()
    groups = [("Test on Shenzhen", [0.937, 0.956]), ("Test on Montgomery", [0.963, 0.978])]
    names = ["Trained on the other site only", "Trained on both sites"]
    figure, axis = plt.subplots(figsize=(WIDTH, 1.9))
    x = np.arange(len(groups))
    width = 0.34
    for index, color in enumerate((GREY, METHODS["unet_pretrained"][1])):
        heights = [group[1][index] for group in groups]
        axis.bar(
            x + (index - 0.5) * (width + 0.02),
            heights,
            width,
            color=color,
            label=names[index],
            zorder=2,
            edgecolor="black",
            linewidth=0.4,
        )
    axis.set_xticks(x, [group[0] for group in groups])
    axis.set_ylim(0.92, 1.0)
    axis.set_ylabel("Mean Dice")
    _grid(axis)
    axis.legend(frameon=False, loc="upper left", fontsize=FONT - 1.5, handlelength=1.0)
    figure.tight_layout(pad=0.1)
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
            axis.bar(
                x + (index - 0.5) * (width + 0.03),
                heights,
                width,
                color=color,
                label=label,
                zorder=2,
                edgecolor="black",
                linewidth=0.4,
            )
        axis.set_title(name, pad=2)
        axis.set_xticks(x, [text for _, text in prompts])
        axis.set_ylim(0, 1.0)
        _grid(axis)
    axes[0].set_ylabel("Mean Dice")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=1.2,
    )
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
        axis.plot(
            jitters,
            ys,
            marker=marker,
            markersize=3.5,
            linewidth=1.0,
            color=color,
            label=name,
            zorder=3,
        )
    axis.set_xticks(jitters)
    axis.set_xlabel("Box jitter per side (%)")
    axis.set_ylabel("Mean Dice")
    _grid(axis)
    axis.legend(frameon=False, loc="lower left", handlelength=1.6)
    figure.tight_layout(pad=0.1)
    _save(figure, output)
    plt.close(figure)


def _run_rows() -> dict:
    """Mean metrics of every aggregated run keyed by dataset, model, fraction and prompt."""
    return {
        (r["dataset"], r["model"], int(r["label_fraction"]), r["prompt"]): r
        for r in _read(RESULTS / "aggregate/main_table.csv")
    }


def _random_init(dataset: str, fraction: int) -> dict:
    """Summary of the ResNet-34 random-initialisation run (UR)."""
    path = RUNS / f"UR__{dataset}__f{fraction}__pnone__s17" / "summary.json"
    return json.loads(path.read_text())


def _random_init_full_label(dataset: str) -> dict[str, float]:
    """Dice, IoU and HD95 of the UR run at full labels, with empty predictions scored 1.0."""
    return _run_metrics(f"UR__{dataset}__f100__pnone__s17")


def _run_metrics(run_id: str) -> dict[str, float]:
    """Mean test Dice, IoU and HD95 of one run, with empty predictions scored HD95 1.0."""
    path = RUNS / run_id / "metrics_per_image.csv"
    rows = [r for r in _read(path) if r.get("split", "test") == "test"]
    hd95 = []
    for row in rows:
        value = float(row["hd95_norm"])
        if float(row.get("pred_empty", 0) or 0) > 0 or not np.isfinite(value):
            value = 1.0
        hd95.append(value)
    return {
        "dice": float(np.mean([float(r["dice"]) for r in rows])),
        "iou": float(np.mean([float(r["iou"]) for r in rows])),
        "hd95_norm": float(np.mean(hd95)),
    }


BEST_AUTOMATIC = "1F5FC9"
BEST_PROMPTED = "C1272D"


def _colour(value: float, colour: str) -> str:
    return f"\\textcolor[HTML]{{{colour}}}{{{value:.3f}}}"


def _colour_best(values: list[float], colour: str, lower_is_better: bool = False) -> list[str]:
    """Format values to three decimals and colour every value tied for the best."""
    rounded = [round(value, 3) for value in values]
    best = min(rounded) if lower_is_better else max(rounded)
    return [_colour(value, colour) if value == best else f"{value:.3f}" for value in rounded]


def _reading_caption(caption: str) -> str:
    """Return a table caption in plain text.

    A caption names the task and datasets, then the compared methods, then how to read the
    metrics. It does not state findings.
    """
    if ". " not in caption:
        raise ValueError("A caption needs a title followed by reading instructions")
    return caption


def main_table_tex(output: Path) -> None:
    """Write full-label Dice, IoU and HD95 in two blocks that follow the test-time input."""
    datasets = [("kvasir", "Kvasir-SEG"), ("isic", "ISIC 2018"), ("chest", "Chest X-ray")]
    blocks = [
        (
            "Automatic segmentation",
            [
                ("U-Net ResNet-34 random", lambda d: _run_metrics(f"UR__{d}__f100__pnone__s17")),
                ("U-Net ResNet-34 ImageNet", lambda d: _run_metrics(f"UP__{d}__f100__pnone__s17")),
            ],
        ),
        (
            "Prompt-guided segmentation",
            [
                ("SAM frozen, point pair", lambda d: _run_metrics(f"S0__{d}__f0__ppoint__s17")),
                ("SAM frozen, tight box", lambda d: _run_metrics(f"S0__{d}__f0__pbox__s17")),
                (
                    "SAM frozen, noisy box",
                    lambda d: _run_metrics(f"S0__{d}__f0__pnoisy_box__s17"),
                ),
                (
                    "SAM adapted, noisy box",
                    lambda d: _run_metrics(f"S1__{d}__f100__pnoisy_box__s17"),
                ),
            ],
        ),
    ]
    caption = (
        "Full-label segmentation on Kvasir-SEG, ISIC 2018 and chest X-ray. Automatic U-Nets and "
        "prompt-guided SAM, reported in separate blocks that are not ranked against each other. "
        "Higher is better for Dice and IoU, lower is better for HD95. HD95 is divided by the "
        "image diagonal, and an empty prediction receives 1.0. Prompts in the second block are "
        "simulated from the reference mask. In each column, the best automatic result is in "
        "blue and the best prompt-guided result is in red. All results use one seed."
    )
    keys = ("dice", "iou", "hd95_norm")
    lower_is_better = {"hd95_norm"}
    colours = [BEST_AUTOMATIC, BEST_PROMPTED]
    header = " & ".join("\\multicolumn{3}{c}{%s}" % name for _, name in datasets)
    rules = "".join("\\cmidrule(lr){%d-%d}" % (2 + 3 * i, 4 + 3 * i) for i in range(3))
    metrics = " & ".join(["Dice$\\uparrow$ & IoU$\\uparrow$ & HD95$\\downarrow$"] * 3)
    out = [
        "\\begin{table*}[t]\n\\centering\n\\caption{%s}\n\\label{tab:main}\n"
        "\\setlength{\\tabcolsep}{5pt}\n\\begin{tabular}{lccccccccc}\n\\toprule"
        % _reading_caption(caption),
        f" & {header}\\\\",
        rules,
        f"Method & {metrics}\\\\",
        "\\midrule",
    ]
    for index, (title, rows) in enumerate(blocks):
        if index:
            out.append("\\midrule")
        out.append("\\multicolumn{10}{l}{\\textit{%s}}\\\\" % title)
        # One list per row, in dataset-major then metric order.
        table = [
            [metric(dataset)[key] for dataset, _ in datasets for key in keys] for _, metric in rows
        ]
        column_keys = [key for _ in datasets for key in keys]
        # The best value is marked within its own block, never across the two blocks.
        columns = [
            _colour_best([row[column] for row in table], colours[index], key in lower_is_better)
            for column, key in enumerate(column_keys)
        ]
        for position, (label, _) in enumerate(rows):
            cells = [column[position] for column in columns]
            out.append(f"{label} & {' & '.join(cells)}\\\\")
    out.append("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    output.write_text("\n".join(out))


def budget_table_tex(output: Path) -> None:
    """Write mean Dice by label budget without ranking across the two tracks."""
    rows = _run_rows()
    unet = unet_values(load(RESULTS / "aggregate/main_table.csv"))
    names = {"kvasir": "Kvasir", "isic": "ISIC", "chest": "Chest"}
    caption = (
        "Segmentation across label budgets on Kvasir-SEG, ISIC 2018 and chest X-ray. ResNet-34 "
        "U-Net with random vs. ImageNet initialization, alongside frozen and adapted SAM with a "
        "noisy box from the reference mask. Values are mean test Dice, and higher is better. "
        "In each row, the better image-only result is in blue and the better prompt-guided "
        "result is in red. Random at 5\\% on ISIC and chest uses the longer run described in "
        "the text."
    )
    out = [
        "\\begin{table}[t]\n\\centering\n\\caption{%s}\n\\label{tab:budget}\n"
        "\\small\n\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{llcccc}\n\\toprule\n"
        "\\multicolumn{6}{c}{Mean test Dice$\\uparrow$}\\\\\n\\midrule\n"
        " & & \\multicolumn{2}{c}{Image only} & \\multicolumn{2}{c}{Prompt-guided}\\\\\n"
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n"
        "Dataset & Labels & \\shortstack{U-Net\\\\Random} & \\shortstack{U-Net\\\\ImageNet} "
        "& \\shortstack{SAM\\\\frozen} & \\shortstack{SAM\\\\adapted}\\\\\n\\midrule"
        % _reading_caption(caption)
    ]
    for index, dataset in enumerate(names):
        if index:
            out.append("\\midrule")
        frozen = float(rows[(dataset, "sam_frozen", 0, "noisy_box")]["dice_mean"])
        for fraction in FRACTIONS:
            automatic = [
                unet[(dataset, model, fraction)] for model in ("unet_random", "unet_pretrained")
            ]
            adapted = float(rows[(dataset, "sam_adapted", fraction, "noisy_box")]["dice_mean"])
            # Each track is compared only within itself, never across the two tracks.
            cells = _colour_best(automatic, BEST_AUTOMATIC) + _colour_best(
                [frozen, adapted], BEST_PROMPTED
            )
            label = names[dataset] if fraction == FRACTIONS[0] else ""
            out.append(f"{label} & {fraction}\\% & " + " & ".join(cells) + " \\\\")
    out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    output.write_text("\n".join(out))


def main() -> None:
    values = load(RESULTS / "aggregate/main_table.csv")
    unet = unet_values(values)
    out = REPO_ROOT / "report/figures"
    prompt_noise(values, out / "prompt_noise")
    main_dice(values, unet, out / "main_dice")
    efficiency(values, unet, out / "efficiency")
    pretraining_gap(unet, out / "pretraining_gap")
    auto_pipeline(out / "auto_pipeline")
    partial_prompt(out / "partial_prompt")
    workload(values, out / "workload")
    main_table_tex(REPO_ROOT / "report/main_table.tex")
    budget_table_tex(REPO_ROOT / "report/budget_table.tex")


if __name__ == "__main__":
    main()
