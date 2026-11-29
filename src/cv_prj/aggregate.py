from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import atomic_json


PENDING_RUN = "S2__isic__f100__ppoint__s17"


def _result_frames(run_root: Path) -> list[pd.DataFrame]:
    frames = []
    for path in sorted((run_root / "results").glob("*/metrics_per_image.csv")):
        try:
            frame = pd.read_csv(path)
            summary_path = path.parent / "summary.json"
            summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        except Exception:
            continue
        for key in ("run_id", "experiment_id", "model", "label_fraction", "seed", "priority", "prompt"):
            frame[key] = summary.get(key, "")
        frames.append(frame)
    return frames


def _summary_rows(run_root: Path) -> list[dict]:
    rows = []
    for path in sorted((run_root / "results").glob("*/summary.json")):
        try:
            row = json.loads(path.read_text())
        except Exception:
            continue
        if row.get("wall_seconds") is not None:
            row["checkpoint_bytes"] = sum(p.stat().st_size for p in path.parent.glob("checkpoint*") if p.is_file())
            rows.append(row)
    return rows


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


def _holm(values: pd.Series) -> pd.Series:
    order = np.argsort(values.to_numpy())
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, float(values.iloc[index]) * (count - rank)))
        adjusted[index] = running
    return pd.Series(adjusted, index=values.index)


def _pending_row() -> dict:
    return {"run_id": PENDING_RUN, "dataset": "isic", "experiment_id": "S2", "model": "sam_adapted", "label_fraction": 100, "prompt": "point", "seed": 17, "status": "pending"}


def _write_main_tables(frame: pd.DataFrame, output: Path, include_pending: bool) -> None:
    metric_columns = ["dice", "iou", "hd95_px", "hd95_norm", "assd_px", "sensitivity", "precision"]
    grouped = frame.groupby(["dataset", "model", "label_fraction", "prompt", "seed"], dropna=False)
    table = grouped[metric_columns].agg(["mean", "std", "count"]).reset_index()
    table.columns = ["_".join(column).strip("_") if isinstance(column, tuple) else column for column in table.columns]
    table["status"] = "complete"
    table.to_csv(output / "main_table.csv", index=False)
    single_seed = frame.groupby(["dataset", "model", "label_fraction", "prompt", "seed"], dropna=False)[metric_columns].mean().reset_index()
    single_seed["status"] = "complete"
    if include_pending:
        pending = _pending_row()
        for column in single_seed.columns:
            pending.setdefault(column, "")
        single_seed = pd.concat([single_seed, pd.DataFrame([pending])[single_seed.columns]], ignore_index=True)
    single_seed.to_csv(output / "table_single_seed.csv", index=False)


def _write_prompt_tables(frame: pd.DataFrame, output: Path, include_pending: bool) -> None:
    prompt = frame[frame["experiment_id"].isin(["S0", "S2"])].copy()
    if not prompt.empty:
        prompt_table = prompt.groupby(["dataset", "experiment_id", "model", "label_fraction", "prompt", "seed"], dropna=False)[["dice", "iou", "hd95_norm", "hd95_px"]].agg(["mean", "std", "count"]).reset_index()
        prompt_table.columns = ["_".join(column).strip("_") if isinstance(column, tuple) else column for column in prompt_table.columns]
        prompt_table["status"] = "complete"
    else:
        prompt_table = pd.DataFrame()
    if include_pending:
        pending = _pending_row()
        for column in prompt_table.columns:
            pending.setdefault(column, "")
        if prompt_table.empty:
            prompt_table = pd.DataFrame([pending])
        elif not ((prompt_table.get("dataset") == "isic") & (prompt_table.get("prompt") == "point") & (prompt_table.get("experiment_id") == "S2")).any():
            prompt_table = pd.concat([prompt_table, pd.DataFrame([pending])[prompt_table.columns]], ignore_index=True)
    prompt_table.to_csv(output / "prompt_sensitivity.csv", index=False)

    noise = frame[frame["experiment_id"] == "PN"].copy()
    if not noise.empty:
        noise["jitter_percent"] = noise["prompt"].str.extract(r"(\d+)", expand=False).astype(float)
        noise.groupby(["dataset", "prompt", "jitter_percent", "seed"], dropna=False)[["dice", "iou", "hd95_norm", "hd95_px"]].agg(["mean", "std", "count"]).reset_index().to_csv(output / "prompt_noise.csv", index=False)
    else:
        pd.DataFrame(columns=["dataset", "prompt", "jitter_percent", "seed"]).to_csv(output / "prompt_noise.csv", index=False)


def _write_cross_site(frame: pd.DataFrame, output: Path) -> None:
    if "source_site" not in frame or "target_site" not in frame:
        pd.DataFrame().to_csv(output / "cross_site_chest.csv", index=False)
        return
    cross = frame[frame["source_site"].notna() & frame["target_site"].notna()].copy()
    if cross.empty:
        pd.DataFrame().to_csv(output / "cross_site_chest.csv", index=False)
        return
    table = cross.groupby(["source_site", "target_site", "model", "seed"], dropna=False)[["dice", "iou", "hd95_norm", "hd95_px"]].agg(["mean", "std", "count"]).reset_index()
    table.columns = ["_".join(column).strip("_") if isinstance(column, tuple) else column for column in table.columns]
    table.to_csv(output / "cross_site_chest.csv", index=False)


def _write_audit(run_root: Path, output: Path) -> None:
    audit_paths = sorted((run_root / "results").glob("*/summary.json"))
    audit = None
    for path in audit_paths:
        try:
            candidate = json.loads(path.read_text())
        except Exception:
            continue
        if candidate.get("experiment_id") == "A0" and "datasets" in candidate:
            audit = candidate
            break
    if audit is None:
        return
    rows = []
    for dataset, details in audit["datasets"].items():
        for split, count in details.get("splits", {}).items():
            rows.append({"dataset": dataset, "split": split, "site": "all", "count": count})
        for site, count in details.get("sites", {}).items():
            rows.append({"dataset": dataset, "split": "all", "site": site, "count": count})
    pd.DataFrame(rows).to_csv(output / "dataset_audit.csv", index=False)
    atomic_json(output / "dataset_audit.json", audit)


def _write_statistics(frame: pd.DataFrame, output: Path) -> None:
    stats = []
    for dataset in sorted(frame["dataset"].dropna().unique()):
        subset = frame[frame["dataset"] == dataset]
        for fraction in sorted(subset["label_fraction"].dropna().unique()):
            for left_model, right_model in (("unet_scratch", "unet_pretrained"), ("unet_pretrained", "sam_adapted"), ("unet_scratch", "sam_adapted"), ("unet_random", "unet_pretrained"), ("unet_scratch", "unet_random")):
                left = subset[(subset["label_fraction"] == fraction) & (subset["model"] == left_model)]
                right = subset[(subset["label_fraction"] == fraction) & (subset["model"] == right_model)]
                if left_model.startswith("unet"):
                    left = left[left["prompt"] == "none"]
                if right_model.startswith("unet"):
                    right = right[right["prompt"] == "none"]
                if left_model == "sam_adapted":
                    left = left[left["prompt"] == "noisy_box"]
                if right_model == "sam_adapted":
                    right = right[right["prompt"] == "noisy_box"]
                if left.empty or right.empty:
                    continue
                joined = left.merge(right, on=["image_id", "seed"], suffixes=("_left", "_right"))
                if len(joined) < 2:
                    continue
                first = joined["dice_left"].to_numpy()
                second = joined["dice_right"].to_numpy()
                effect, low, high = _bootstrap(first, second)
                stats.append({"dataset": dataset, "fraction": fraction, "contrast": f"{left_model}_vs_{right_model}", "n": len(joined), "p_raw": _paired_permutation(first, second), "effect_median": effect, "ci_low": low, "ci_high": high})
    result = pd.DataFrame(stats)
    if not result.empty:
        result = result.sort_values(["dataset", "fraction", "p_raw"]).reset_index(drop=True)
        result["p_holm"] = result.groupby(["dataset", "fraction"], group_keys=False)["p_raw"].transform(_holm)
    result.to_csv(output / "paired_tests.csv", index=False)


def _save_figure(figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    import matplotlib.pyplot as plt

    plt.close(figure)


def _write_figures(frame: pd.DataFrame, output: Path, include_pending: bool) -> None:
    import matplotlib.pyplot as plt

    for dataset, subset in frame.groupby("dataset"):
        figure, axis = plt.subplots(figsize=(6, 4))
        for model, values in subset.groupby("model"):
            curve = values.groupby("label_fraction")["dice"].mean().reset_index()
            if not curve.empty:
                axis.plot(curve["label_fraction"], curve["dice"], marker="o", label=model)
        if dataset == "isic" and include_pending:
            axis.scatter([100], [0.03], marker="x", color="black", label="S2 point pending")
            axis.annotate("S2 point pending", (100, 0.03), xytext=(55, 0.08), fontsize=7)
        axis.set_xlabel("Labeled training fraction")
        axis.set_ylabel("Mean per-image Dice")
        axis.set_title(f"Annotation efficiency, {dataset}")
        axis.legend(fontsize=7)
        _save_figure(figure, output / f"label_curve_{dataset}.png")

    prompt = frame[frame["experiment_id"].isin(["S0", "S2"])].copy()
    for dataset, subset in prompt.groupby("dataset"):
        figure, axis = plt.subplots(figsize=(6, 4))
        values = subset.groupby("prompt")["dice"].mean()
        if not values.empty:
            axis.bar(values.index, values.values)
        if dataset == "isic" and include_pending and "point" not in values.index:
            axis.text(0.5, 0.08, "S2 point pending", transform=axis.transAxes, ha="center", fontsize=8)
        axis.set_ylim(0, 1)
        axis.set_ylabel("Mean per-image Dice")
        axis.set_title(f"SAM prompt sensitivity, {dataset}")
        _save_figure(figure, output / f"prompt_sensitivity_{dataset}.png")

    noise = frame[frame["experiment_id"] == "PN"].copy()
    if not noise.empty:
        noise["jitter_percent"] = noise["prompt"].str.extract(r"(\d+)", expand=False).astype(float)
        for dataset, subset in noise.groupby("dataset"):
            curve = subset.groupby("jitter_percent")["dice"].mean().reset_index()
            figure, axis = plt.subplots(figsize=(6, 4))
            axis.plot(curve["jitter_percent"], curve["dice"], marker="o")
            axis.set_xlabel("Box jitter (%)")
            axis.set_ylabel("Mean per-image Dice")
            axis.set_title(f"SAM prompt noise, {dataset}")
            _save_figure(figure, output / f"prompt_noise_{dataset}.png")

    failure = frame.copy()
    failure["_dice"] = pd.to_numeric(failure["dice"], errors="coerce")
    failure["_pred_empty"] = pd.to_numeric(failure.get("pred_empty", 0), errors="coerce").fillna(0)
    failure = failure[(failure["_dice"] <= 0.20) | (failure["_pred_empty"] > 0.5)]
    counts = failure.groupby(["dataset", "model"]).size().sort_values(ascending=False).head(12)
    if not counts.empty:
        figure, axis = plt.subplots(figsize=(8, 4))
        labels = [f"{dataset}:{model}" for dataset, model in counts.index]
        axis.bar(np.arange(len(counts)), counts.to_numpy(), color="#b44")
        axis.set_xticks(np.arange(len(counts)), labels, rotation=70, ha="right", fontsize=6)
        axis.set_ylabel("Failure count")
        axis.set_title("Fixed-rule failure panel")
        _save_figure(figure, output / "failure_panel.png")

    chosen = []
    for dataset, subset in frame.groupby("dataset"):
        chosen.extend(subset.sort_values("dice").head(4).to_dict("records"))
    if chosen:
        figure, axes = plt.subplots(len(chosen), 3, figsize=(8, max(3, len(chosen) * 1.8)))
        axes = np.atleast_2d(axes)
        for row_index, value in enumerate(chosen):
            path = output.parent / "results" / str(value.get("run_id")) / "predictions" / f"{value['image_id']}.npz"
            if not path.exists():
                continue
            arrays = np.load(path)
            axes[row_index, 0].imshow(arrays["target"], cmap="gray")
            axes[row_index, 1].imshow(arrays["prediction"], cmap="gray")
            axes[row_index, 2].imshow(arrays["target"], cmap="gray")
            axes[row_index, 2].imshow(arrays["prediction"], cmap="magma", alpha=0.35)
            axes[row_index, 0].set_ylabel(str(value["dataset"]), fontsize=6)
        for axis in axes.ravel():
            axis.axis("off")
        _save_figure(figure, output / "qualitative.png")


def aggregate(kind: str, run_root: Path) -> dict:
    frames = _result_frames(run_root)
    if not frames:
        return {"status": "no completed result files"}
    frame = pd.concat(frames, ignore_index=True)
    output = run_root / "aggregate"
    output.mkdir(parents=True, exist_ok=True)
    pending_path = run_root / "results" / PENDING_RUN
    include_pending = not (pending_path.joinpath("summary.json").exists() and pending_path.joinpath("metrics_per_image.csv").exists())
    _write_main_tables(frame, output, include_pending)
    _write_prompt_tables(frame, output, include_pending)
    _write_cross_site(frame, output)
    _write_audit(run_root, output)
    _write_statistics(frame, output)
    pd.DataFrame(_summary_rows(run_root)).to_csv(output / "efficiency.csv", index=False)
    failure_columns = [column for column in ("dataset", "image_id", "model", "label_fraction", "seed", "prompt", "dice", "hd95_norm", "pred_empty") if column in frame]
    frame.sort_values(["dice", "hd95_norm"], ascending=[True, False])[failure_columns].head(50).to_csv(output / "failure_cases.csv", index=False)
    _write_figures(frame, output, include_pending)
    report = {"status": "done", "kind": kind, "rows": len(frame), "result_files": len(frames), "pending_runs": [PENDING_RUN] if include_pending else [], "output": str(output)}
    atomic_json(output / f"{kind}.json", report)
    return report
