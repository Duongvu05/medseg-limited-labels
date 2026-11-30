"""Single-column charts for the report.

Every chart is drawn at the printed width of one IEEE column (3.5 in) with serif fonts,
so the text matches the paper and nothing is rescaled. Each method keeps one colour and
marker in every figure, so identity never depends on colour alone.

- prompt_comparison: frozen and adapted SAM with box, noisy box and point prompts.
- prompt_noise: frozen SAM Dice against box jitter.
- main_dice: full-label Dice for the automatic and prompt-guided methods.
- efficiency: Dice against the labeled fraction, U-Net panel above SAM panel.
- pretraining_gap: ImageNet minus random initialisation of the same ResNet-34 U-Net.
- auto_pipeline: U-Net mask to box to frozen SAM against the plain U-Net.
- partial_prompt: prompt only the most uncertain images, with a random control.
- workload: masks, prompted images and automatic inferences per strategy.
- cross_site: chest cross-site Dice.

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
    """Dice for US, UP and UR at every label fraction."""
    out = {}
    for dataset, _ in DATASETS:
        for fraction in FRACTIONS:
            out[(dataset, "unet_scratch", fraction)] = values[
                (dataset, "unet_scratch", fraction, "none")
            ]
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
            "U-Net scratch",
            METHODS["unet_scratch"][1],
            False,
            lambda d: unet[(d, "unet_scratch", 100)],
        ),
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
        positions = x + (index - 2) * (width + 0.01)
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
        for position, height in zip(positions, heights):
            axis.text(
                position,
                height + 0.004,
                f"{height:.2f}".lstrip("0"),
                ha="center",
                va="bottom",
                fontsize=FONT - 3,
                rotation=90,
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
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(WIDTH, 3.6), sharex=True)
    xs = list(range(len(FRACTIONS)))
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
            [-1],
            [values[(dataset, "sam_frozen", 0, "noisy_box")]],
            marker="s",
            s=14,
            color=color,
            edgecolor="black",
            linewidth=0.5,
            label=f"{name}, frozen (0 masks)",
            zorder=4,
        )
    top.set_title("(a) Automatic, image only. Solid ImageNet, dashed random", pad=2, fontsize=FONT)
    bottom.set_title(
        "(b) Prompt-guided, noisy box. Line adapted, square frozen", pad=2, fontsize=FONT
    )
    bottom.set_xticks([-1] + xs, ["0"] + [str(f) for f in FRACTIONS])
    bottom.set_xlabel("Labeled training images (%)")
    for axis in (top, bottom):
        axis.set_ylabel("Mean Dice")
        _grid(axis)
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
    figure.tight_layout(pad=0.2, h_pad=0.8, rect=(0, 0, 1, 0.95))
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
        axis.plot(
            xs,
            [
                unet[(dataset, "unet_random", f)] - unet[(dataset, "unet_scratch", f)]
                for f in FRACTIONS
            ],
            marker=marker,
            markersize=3,
            linewidth=0.8,
            color=color,
            linestyle=":",
            markerfacecolor="white",
            zorder=3,
        )
    axis.axhline(0, color="#444444", linewidth=0.6, zorder=1)
    axis.set_xticks(xs, [str(f) for f in FRACTIONS])
    axis.set_xlabel("Labeled training images (%)")
    axis.set_ylabel("Dice difference")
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
    style_keys = [
        Line2D([0], [0], color="#444444", linewidth=1.0, label="UP \u2212 UR (ImageNet)"),
        Line2D(
            [0],
            [0],
            color="#444444",
            linewidth=0.8,
            linestyle=":",
            label="UR \u2212 US (architecture, recipe)",
        ),
    ]
    small = FONT - 1.5
    first = axis.legend(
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
    axis.add_artist(first)
    axis.legend(
        handles=style_keys,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        ncol=1,
        frameon=False,
        fontsize=small,
        handlelength=1.8,
        labelspacing=0.15,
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
        selected = [r for r in rows if r["dataset"] == dataset]
        series = [
            (
                "U-Net alone",
                [float(r["unet"]) for r in selected],
                METHODS["unet_pretrained"][1],
                "-",
                "D",
            ),
            ("U-Net box into SAM", [float(r["unet_to_sam_box"]) for r in selected], RED, "-", "o"),
            (
                "Reference box into SAM",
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
        handlelength=1.6,
        columnspacing=0.8,
        fontsize=FONT - 1.5,
    )
    figure.tight_layout(pad=0.1, w_pad=0.4, rect=(0, 0.04, 1, 0.88))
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
    for axis, (dataset, name) in zip(axes, DATASETS):
        strategies = [
            ("SAM,\nprompt\nall", 0, deploy, 0, values[(dataset, "sam_frozen", 0, "noisy_box")]),
            ("U-Net\n10%", n_train[f"{dataset}_10"], 0, deploy, partial[(dataset, 10, 0.0)]),
            (
                "U-Net\n10%\n+25%\nprompts",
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
        axis.set_title(name, pad=2, fontsize=FONT)
        axis.set_xticks(
            x,
            [s[0] for s in strategies],
            fontsize=FONT - 3.5,
        )
        _grid(axis)
    handles, labs = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labs,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=1.0,
        columnspacing=0.8,
        fontsize=FONT - 1.5,
    )
    figure.tight_layout(pad=0.2, h_pad=0.6, rect=(0, 0, 1, 0.92))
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
        bars = axis.bar(
            x + (index - 0.5) * (width + 0.02),
            heights,
            width,
            color=color,
            label=names[index],
            zorder=2,
            edgecolor="black",
            linewidth=0.4,
        )
        for bar, height in zip(bars, heights):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.001,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=FONT - 1.5,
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


def appendix_tables(output: Path) -> None:
    """Write the two appendix tables (full-label IoU and HD95, Dice at every fraction)."""
    rows = {
        (r["dataset"], r["model"], int(r["label_fraction"]), r["prompt"]): r
        for r in _read(RESULTS / "aggregate/main_table.csv")
    }
    names = [
        ("kvasir", "Kvasir-SEG"),
        ("isic", "ISIC 2018"),
        ("chest", "Chest X-ray (Montgomery + Shenzhen)"),
    ]

    def random_init(dataset: str, fraction: int) -> dict:
        return json.loads(
            (RUNS / f"UR__{dataset}__f{fraction}__pnone__s17" / "summary.json").read_text()
        )

    out = [
        "\\begin{table}[t]\n\\centering\n\\caption{Full-label comparison with IoU and HD95. The U-Net models see only the image. Both SAM models receive a noisy box derived from the reference mask, so the SAM rows are target-derived prompt-guided results. Empty predictions receive a normalized HD95 of 1.0. The UR row at 100\\% labels uses the standard recipe.}\n\\label{tab:appendix_main}\n\\setlength{\\tabcolsep}{6pt}\n\\begin{tabular}{lccc}\n\\toprule"
    ]
    for index, (dataset, name) in enumerate(names):
        if index:
            out.append("\\midrule")
        out.append(
            "\\multicolumn{4}{c}{\\textbf{%s}}\\\\\n\\midrule\nMethod & Dice$\\uparrow$ & IoU$\\uparrow$ & HD95$\\downarrow$\\\\\n\\midrule"
            % name
        )
        lines = [
            ("U-Net scratch", rows[(dataset, "unet_scratch", 100, "none")]),
            ("U-Net ResNet-34 random", None),
            ("U-Net ResNet-34 ImageNet", rows[(dataset, "unet_pretrained", 100, "none")]),
            ("SAM frozen, noisy box", rows[(dataset, "sam_frozen", 0, "noisy_box")]),
            ("SAM adapted, noisy box", rows[(dataset, "sam_adapted", 100, "noisy_box")]),
        ]
        for label, row in lines:
            if row is None:
                summary = random_init(dataset, 100)
                dice, iou, hd95 = (
                    summary["dice_mean"],
                    summary["iou_mean"],
                    summary["hd95_norm_mean"],
                )
            else:
                dice, iou, hd95 = (
                    float(row["dice_mean"]),
                    float(row["iou_mean"]),
                    float(row["hd95_norm_mean"]),
                )
            out.append("%s & %.3f & %.3f & %.3f\\\\" % (label, dice, iou, hd95))
    out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    long_runs = {
        r["dataset"]: float(r["long_run_test_dice"])
        for r in _read(RESULTS / "aggregate/ur/ur_5pct_convergence.csv")
    }
    out.append(
        "\\begin{table}[t]\n\\centering\n\\caption{Mean test Dice at every label fraction. SAM adapted uses a noisy box derived from the reference mask. The UR value at 5\\% labels is the longer run described in the setup, stopped by hand on chest and ISIC.}\n\\label{tab:appendix_budget}\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{llcccc}\n\\toprule\nDataset & Labels & US & UR & UP & SAM adapted\\\\\n\\midrule"
    )
    for index, (dataset, _) in enumerate(names):
        if index:
            out.append("\\midrule")
        short = {"kvasir": "Kvasir", "isic": "ISIC", "chest": "Chest"}[dataset]
        for fraction in FRACTIONS:
            scratch = float(rows[(dataset, "unet_scratch", fraction, "none")]["dice_mean"])
            pretrained = float(rows[(dataset, "unet_pretrained", fraction, "none")]["dice_mean"])
            adapted = float(rows[(dataset, "sam_adapted", fraction, "noisy_box")]["dice_mean"])
            random = (
                long_runs[dataset] if fraction == 5 else random_init(dataset, fraction)["dice_mean"]
            )
            out.append(
                "%s & %d\\%% & %.3f & %.3f & %.3f & %.3f\\\\"
                % (short if fraction == 5 else "", fraction, scratch, random, pretrained, adapted)
            )
    out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    output.write_text("\n".join(out))


def main() -> None:
    values = load(RESULTS / "aggregate/main_table.csv")
    unet = unet_values(values)
    out = REPO_ROOT / "report/figures"
    prompt_comparison(values, out / "prompt_comparison")
    prompt_noise(values, out / "prompt_noise")
    main_dice(values, unet, out / "main_dice")
    efficiency(values, unet, out / "efficiency")
    pretraining_gap(unet, out / "pretraining_gap")
    auto_pipeline(out / "auto_pipeline")
    partial_prompt(out / "partial_prompt")
    workload(values, out / "workload")
    cross_site(out / "cross_site")
    appendix_tables(REPO_ROOT / "report/appendix_tables.tex")


if __name__ == "__main__":
    main()
