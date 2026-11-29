"""Offline analysis for the instructor's first comment and the budget-split question.

It reads the per-image tables of the A1 and AP runs and writes four things.

1. ``epoch0_audit.csv`` shows what the adapted SAM table looks like when epoch 0
   (the untrained adapter) is a checkpoint candidate under the same validation rule.
2. ``pipeline_table.csv`` compares the automatic U-Net to SAM pipeline with the U-Net
   alone and with ground-truth prompts, on the same test images.
3. ``partial_prompt.csv`` prompts only the k percent most uncertain images and uses the
   U-Net mask for the rest. Selection uses the model entropy only. A random control and
   an oracle selection (diagnostic only) are stored next to it.
4. ``cost_model.csv`` and ``break_even.csv`` price training masks against prompts for a
   range of mask to prompt cost ratios and deployment sizes. This is a sensitivity
   analysis. The ratios are assumptions and not measured costs.

Everything uses the single training seed 17 and the frozen split. Bootstrap intervals
resample test images only. They do not measure training or subset variance.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
POD = Path(os.environ.get("MEDSEG_POD_LIGHT", ROOT / "results" / "pod_light"))
LAB = Path(os.environ.get("MEDSEG_LAB_LIGHT", ROOT / "results" / "lab_light"))
OUT = Path(os.environ.get("MEDSEG_BUDGET_OUT", ROOT / "results" / "aggregate" / "budget"))
DATASETS = ("kvasir", "isic", "chest")
FRACTIONS = (5, 10, 25, 50, 100)
PROMPT_SHARES = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
COST_RATIOS = (5, 10, 20)
DEPLOY_SIZES = (100, 1000, 10000)
SEED = 17


def _read(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _column(rows: list[dict], key: str) -> np.ndarray:
    return np.array([float(row[key]) for row in rows], dtype=np.float64)


def _ap(dataset: str, fraction: int) -> list[dict]:
    return _read(LAB / f"AP__{dataset}__f{fraction}__pnone__s{SEED}" / "metrics_per_image.csv")


def _adapted_dir(dataset: str, fraction: int) -> Path:
    family = "B5" if fraction == 5 else "S1"
    return POD / f"{family}__{dataset}__f{fraction}__pnoisy_box__s{SEED}"


def _n_train() -> dict[str, int]:
    return json.loads((POD / "n_train_masks.json").read_text())


def _bootstrap(values: np.ndarray, draws: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    index = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[index].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def epoch0_audit() -> list[dict]:
    """Apply the validation rule with epoch 0 added to the candidates."""
    rows = []
    for dataset in DATASETS:
        summary = json.loads((LAB / f"A1__{dataset}__f0__pnoisy_box__s{SEED}" / "summary.json").read_text())
        epoch0_val, epoch0_test = float(summary["epoch0_val_dice"]), float(summary["dice_mean"])
        frozen = json.loads((POD / f"S0__{dataset}__f0__pnoisy_box__s{SEED}" / "summary.json").read_text())
        for fraction in FRACTIONS:
            directory = _adapted_dir(dataset, fraction)
            history = json.loads((directory / "history.json").read_text())["history"]
            best = max(history, key=lambda item: item["val_dice"])
            trained_test = float(json.loads((directory / "summary.json").read_text())["dice_mean"])
            take_epoch0 = epoch0_val > best["val_dice"] + 1e-4
            rows.append(
                {
                    "dataset": dataset,
                    "label_fraction": fraction,
                    "trained_best_epoch": best["epoch"],
                    "trained_best_val": round(best["val_dice"], 4),
                    "epoch0_val": round(epoch0_val, 4),
                    "selected": "epoch0" if take_epoch0 else "trained",
                    "reported_test_dice": round(trained_test, 4),
                    "epoch0_test_dice": round(epoch0_test, 4),
                    "corrected_test_dice": round(epoch0_test if take_epoch0 else trained_test, 4),
                    "frozen_sam_noisy_box_test": round(float(frozen["dice_mean"]), 4),
                }
            )
    _write("epoch0_audit.csv", rows)
    return rows


def pipeline_table() -> list[dict]:
    rows = []
    for dataset in DATASETS:
        for fraction in FRACTIONS:
            table = _ap(dataset, fraction)
            unet, auto = _column(table, "unet_dice"), _column(table, "autobox_dice")
            gt, noisy = _column(table, "gtbox_dice"), _column(table, "noisybox_dice")
            low, high = _bootstrap(auto - unet)
            rows.append(
                {
                    "dataset": dataset,
                    "label_fraction": fraction,
                    "n_test": len(table),
                    "unet": round(unet.mean(), 4),
                    "unet_to_sam_box": round(auto.mean(), 4),
                    "gt_box_sam": round(gt.mean(), 4),
                    "noisy_box_sam": round(noisy.mean(), 4),
                    "auto_minus_unet": round((auto - unet).mean(), 4),
                    "auto_minus_unet_ci_low": round(low, 4),
                    "auto_minus_unet_ci_high": round(high, 4),
                    "auto_box_iou_with_gt_box": round(_column(table, "autobox_box_iou").mean(), 4),
                    "unet_empty_rate": round(_column(table, "unet_pred_empty").mean(), 4),
                }
            )
    _write("pipeline_table.csv", rows)
    return rows


def _selected_dice(unet: np.ndarray, prompted: np.ndarray, order: np.ndarray, share: float) -> float:
    count = int(round(share * len(unet)))
    values = unet.copy()
    chosen = order[:count]
    values[chosen] = prompted[chosen]
    return float(values.mean())


def _spearman(first: np.ndarray, second: np.ndarray) -> float:
    rank_first = np.argsort(np.argsort(first)).astype(np.float64)
    rank_second = np.argsort(np.argsort(second)).astype(np.float64)
    return float(np.corrcoef(rank_first, rank_second)[0, 1])


def partial_prompt() -> list[dict]:
    """Prompt the k percent most uncertain images with a noisy box. The rest keep the U-Net mask."""
    rows = []
    for dataset in DATASETS:
        for fraction in FRACTIONS:
            table = _ap(dataset, fraction)
            unet, noisy = _column(table, "unet_dice"), _column(table, "noisybox_dice")
            entropy = _column(table, "unet_entropy")
            by_entropy = np.argsort(-entropy, kind="stable")
            by_truth = np.argsort(unet, kind="stable")
            rho = _spearman(entropy, 1.0 - unet)
            for share in PROMPT_SHARES:
                rows.append(
                    {
                        "dataset": dataset,
                        "label_fraction": fraction,
                        "prompt_share": share,
                        "entropy_selected": round(_selected_dice(unet, noisy, by_entropy, share), 4),
                        # Random choice is independent of the per-image values, so its expectation is exact.
                        "random_expected": round((1 - share) * unet.mean() + share * noisy.mean(), 4),
                        "oracle_selected_diagnostic": round(_selected_dice(unet, noisy, by_truth, share), 4),
                        "spearman_entropy_vs_error": round(rho, 4),
                    }
                )
    _write("partial_prompt.csv", rows)
    return rows


def _frontier(points: list[dict]) -> list[dict]:
    kept, best = [], -1.0
    for point in sorted(points, key=lambda item: (item["cost"], -item["dice"])):
        if point["dice"] > best + 1e-9:
            kept.append(point)
            best = point["dice"]
    return kept


def cost_model() -> tuple[list[dict], list[dict]]:
    """Price masks against prompts. Costs are in units of one box prompt."""
    n_train = _n_train()
    partial = {(row["dataset"], row["label_fraction"], row["prompt_share"]): row for row in partial_prompt()}
    frontier_rows, break_rows = [], []
    for dataset in DATASETS:
        prompt_only = float(np.mean(_column(_ap(dataset, 100), "noisybox_dice")))
        for ratio in COST_RATIOS:
            for size in DEPLOY_SIZES:
                points = [{"strategy": "prompt all, no masks", "masks": 0, "share": 1.0, "cost": float(size), "dice": prompt_only}]
                for fraction in FRACTIONS:
                    for share in PROMPT_SHARES:
                        masks = n_train[f"{dataset}_{fraction}"]
                        points.append(
                            {
                                "strategy": f"U-Net {fraction}% masks, prompt {int(share * 100)}%",
                                "masks": masks,
                                "share": share,
                                "cost": ratio * masks + share * size,
                                "dice": partial[(dataset, fraction, share)]["entropy_selected"],
                            }
                        )
                for point in _frontier(points):
                    frontier_rows.append({"dataset": dataset, "cost_ratio": ratio, "deploy_size": size, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in point.items()}})
            # Break-even deployment size. Prompting every image is cheaper below it and masks are cheaper above it.
            reaching = [f for f in FRACTIONS if partial[(dataset, f, 0.0)]["entropy_selected"] >= prompt_only]
            if reaching:
                masks = n_train[f"{dataset}_{reaching[0]}"]
                break_rows.append({"dataset": dataset, "cost_ratio": ratio, "prompt_only_dice": round(prompt_only, 4), "smallest_fraction_matching": reaching[0], "masks": masks, "break_even_deploy_size": ratio * masks})
            else:
                best = partial[(dataset, 100, 0.0)]["entropy_selected"]
                break_rows.append({"dataset": dataset, "cost_ratio": ratio, "prompt_only_dice": round(prompt_only, 4), "smallest_fraction_matching": "none", "masks": n_train[f"{dataset}_100"], "break_even_deploy_size": "U-Net at 100% reaches %.4f only" % best})
    _write("cost_model.csv", frontier_rows)
    _write("break_even.csv", break_rows)
    return frontier_rows, break_rows


def figures() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    partial = _read(OUT / "partial_prompt.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharex=True)
    for axis, dataset in zip(axes, DATASETS):
        for fraction, colour in ((10, "#1f77b4"), (100, "#d62728")):
            rows = [r for r in partial if r["dataset"] == dataset and int(r["label_fraction"]) == fraction]
            share = [float(r["prompt_share"]) * 100 for r in rows]
            axis.plot(share, [float(r["entropy_selected"]) for r in rows], "-o", color=colour, label=f"{fraction}% masks, by entropy")
            axis.plot(share, [float(r["random_expected"]) for r in rows], "--", color=colour, alpha=0.6, label=f"{fraction}% masks, random")
        axis.set_title(dataset)
        axis.set_xlabel("images prompted (%)")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("Dice")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "partial_prompt.png", dpi=200)
    plt.close(fig)

    frontier = _read(OUT / "cost_model.csv")
    fig, axes = plt.subplots(len(DEPLOY_SIZES), 3, figsize=(11, 8), sharey="col")
    for row_index, size in enumerate(DEPLOY_SIZES):
        for col_index, dataset in enumerate(DATASETS):
            axis = axes[row_index][col_index]
            for ratio, colour in zip(COST_RATIOS, ("#2a9d8f", "#e9c46a", "#e76f51")):
                rows = [r for r in frontier if r["dataset"] == dataset and int(r["cost_ratio"]) == ratio and int(r["deploy_size"]) == size]
                axis.step([float(r["cost"]) for r in rows], [float(r["dice"]) for r in rows], where="post", color=colour, label=f"c_m/c_b = {ratio}")
            axis.set_xscale("log")
            axis.grid(alpha=0.3)
            if row_index == 0:
                axis.set_title(dataset)
            if col_index == 0:
                axis.set_ylabel(f"N = {size}\nDice")
            if row_index == len(DEPLOY_SIZES) - 1:
                axis.set_xlabel("total cost (prompt units)")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "cost_frontier.png", dpi=200)
    plt.close(fig)


def main() -> None:
    audit = epoch0_audit()
    pipeline = pipeline_table()
    cost_model()
    figures()
    flips = [r for r in audit if r["selected"] == "epoch0"]
    print(f"epoch0 audit rows {len(audit)}, cells where epoch 0 wins {len(flips)}")
    print(f"pipeline rows {len(pipeline)}, outputs in {OUT}")


if __name__ == "__main__":
    main()
