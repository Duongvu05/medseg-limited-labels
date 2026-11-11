from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .common import atomic_json, write_csv


def _result_frames(run_root: Path) -> list[pd.DataFrame]:
    frames = []
    for path in (run_root / "results").glob("*/metrics_per_image.csv"):
        try:
            frame = pd.read_csv(path)
        except Exception:
            continue
        summary_path = path.parent / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            for key in ("run_id", "experiment_id", "model", "label_fraction", "seed", "priority", "prompt"):
                frame[key] = summary.get(key, "")
        frames.append(frame)
    return frames


def _paired_permutation(first: np.ndarray, second: np.ndarray, repeats: int = 10000, seed: int = 17) -> float:
    difference = first - second
    observed = abs(float(difference.mean()))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(repeats, len(difference)))
    null = np.abs((signs * difference).mean(axis=1))
    return float((1 + (null >= observed).sum()) / (repeats + 1))


def _bootstrap(first: np.ndarray, second: np.ndarray, repeats: int = 10000, seed: int = 29) -> tuple[float, float, float]:
    difference = first - second
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(difference), size=(repeats, len(difference)))
    means = difference[indices].mean(axis=1)
    return float(np.median(difference)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def aggregate(kind: str, run_root: Path) -> dict:
    frames = _result_frames(run_root)
    if not frames:
        return {"status": "no completed result files"}
    frame = pd.concat(frames, ignore_index=True)
    output = run_root / "aggregate"
    output.mkdir(parents=True, exist_ok=True)
    means = frame.groupby(["dataset", "model", "label_fraction", "prompt"], dropna=False)[["dice", "iou", "hd95_px", "hd95_norm", "assd_px", "sensitivity", "precision"]].agg(["mean", "std"]).reset_index()
    means.to_csv(output / "table_mean_std.csv", index=False)
    if kind == "efficiency":
        summaries = []
        for summary_path in (run_root / "results").glob("*/summary.json"):
            try:
                summary = json.loads(summary_path.read_text())
            except Exception:
                continue
            summaries.append({key: summary.get(key, "") for key in ("run_id", "experiment_id", "dataset", "model", "label_fraction", "seed", "wall_seconds", "device", "n_images")})
        if summaries:
            pd.DataFrame(summaries).to_csv(output / "efficiency.csv", index=False)
    if kind == "failure_analysis":
        failure_columns = [column for column in ("dataset", "image_id", "model", "label_fraction", "seed", "prompt", "dice", "hd95_norm", "pred_empty") if column in frame]
        frame.sort_values(["dice", "hd95_norm"], ascending=[True, False])[failure_columns].head(50).to_csv(output / "failure_cases.csv", index=False)
    stats = []
    for dataset in sorted(frame["dataset"].dropna().unique()):
        subset = frame[frame["dataset"] == dataset]
        for fraction in sorted(subset["label_fraction"].dropna().unique()):
            left = subset[(subset["label_fraction"] == fraction) & (subset["model"] == "unet_scratch")]
            for right_model in ("unet_pretrained", "sam_adapted"):
                right = subset[(subset["label_fraction"] == fraction) & (subset["model"] == right_model)]
                if left.empty or right.empty:
                    continue
                joined = left.merge(right, on=["image_id", "seed"], suffixes=("_left", "_right"))
                if len(joined) < 2:
                    continue
                p = _paired_permutation(joined["dice_left"].to_numpy(), joined["dice_right"].to_numpy())
                effect, low, high = _bootstrap(joined["dice_left"].to_numpy(), joined["dice_right"].to_numpy())
                stats.append({"dataset": dataset, "fraction": fraction, "contrast": f"scratch_vs_{right_model}", "n": len(joined), "p_raw": p, "effect_median": effect, "ci_low": low, "ci_high": high})
    if stats:
        stats_frame = pd.DataFrame(stats).sort_values("p_raw")
        stats_frame["p_holm"] = np.minimum(1.0, stats_frame["p_raw"] * np.arange(1, len(stats_frame) + 1))
        stats_frame.to_csv(output / "paired_tests.csv", index=False)
    try:
        import matplotlib.pyplot as plt

        for dataset, subset in frame.groupby("dataset"):
            plt.figure(figsize=(6, 4))
            for model, values in subset.groupby("model"):
                curve = values.groupby("label_fraction")["dice"].agg(["mean", "std"]).reset_index()
                if curve.empty:
                    continue
                plt.errorbar(curve["label_fraction"], curve["mean"], yerr=curve["std"].fillna(0), marker="o", label=model)
            plt.xlabel("Labeled training fraction")
            plt.ylabel("Mean per-image Dice")
            plt.title(f"Annotation efficiency, {dataset}")
            plt.legend(fontsize=7)
            plt.tight_layout()
            plt.savefig(output / f"label_curve_{dataset}.png", dpi=180)
            plt.close()
        if kind == "qualitative":
            for dataset, subset in frame.groupby("dataset"):
                chosen = subset.sort_values("dice").head(4)
                if chosen.empty:
                    continue
                figure, axes = plt.subplots(len(chosen), 3, figsize=(8, max(3, len(chosen) * 2.5)))
                axes = np.atleast_2d(axes)
                for row_index, (_, value) in enumerate(chosen.iterrows()):
                    prediction_path = run_root / "results" / str(value.get("run_id")) / "predictions" / f"{value['image_id']}.npz"
                    if not prediction_path.exists():
                        continue
                    arrays = np.load(prediction_path)
                    axes[row_index, 0].imshow(arrays["target"], cmap="gray")
                    axes[row_index, 1].imshow(arrays["prediction"], cmap="gray")
                    axes[row_index, 2].imshow(arrays["target"], cmap="gray")
                    axes[row_index, 2].imshow(arrays["prediction"], cmap="magma", alpha=0.35)
                    axes[row_index, 0].set_ylabel(str(value["image_id"])[:16], fontsize=6)
                for axis in axes.ravel():
                    axis.axis("off")
                figure.tight_layout()
                figure.savefig(output / f"qualitative_{dataset}.png", dpi=180)
                plt.close(figure)
    except Exception as error:
        atomic_json(output / "plot_error.json", {"error": repr(error)})
    report = {"status": "done", "kind": kind, "rows": len(frame), "result_files": len(frames), "output": str(output)}
    atomic_json(output / f"{kind}.json", report)
    return report

