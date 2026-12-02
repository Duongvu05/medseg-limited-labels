"""Tables from the per-run result files (main, prompt, cross-site, efficiency and failure tables)."""

from __future__ import annotations

import json
from pathlib import Path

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
        for key in (
            "run_id",
            "experiment_id",
            "model",
            "label_fraction",
            "seed",
            "priority",
            "prompt",
        ):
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
            row["checkpoint_bytes"] = sum(
                p.stat().st_size for p in path.parent.glob("checkpoint*") if p.is_file()
            )
            rows.append(row)
    return rows


def _pending_row() -> dict:
    return {
        "run_id": PENDING_RUN,
        "dataset": "isic",
        "experiment_id": "S2",
        "model": "sam_adapted",
        "label_fraction": 100,
        "prompt": "point",
        "seed": 17,
        "status": "pending",
    }


def _write_main_tables(frame: pd.DataFrame, output: Path, include_pending: bool) -> None:
    metric_columns = ["dice", "iou", "hd95_px", "hd95_norm", "assd_px", "sensitivity", "precision"]
    grouped = frame.groupby(["dataset", "model", "label_fraction", "prompt", "seed"], dropna=False)
    table = grouped[metric_columns].agg(["mean", "std", "count"]).reset_index()
    table.columns = [
        "_".join(column).strip("_") if isinstance(column, tuple) else column
        for column in table.columns
    ]
    table["status"] = "complete"
    table.to_csv(output / "main_table.csv", index=False)
    single_seed = pd.DataFrame(
        frame.groupby(["dataset", "model", "label_fraction", "prompt", "seed"], dropna=False)[
            metric_columns
        ].mean()
    ).reset_index()
    single_seed["status"] = "complete"
    if include_pending:
        pending = _pending_row()
        for column in single_seed.columns:
            pending.setdefault(column, "")
        single_seed = pd.concat(
            [single_seed, pd.DataFrame([pending])[single_seed.columns]], ignore_index=True
        )
    single_seed.to_csv(output / "table_single_seed.csv", index=False)


def _write_prompt_tables(frame: pd.DataFrame, output: Path, include_pending: bool) -> None:
    prompt = frame[frame["experiment_id"].isin(["S0", "S2"])].copy()
    if not prompt.empty:
        prompt_table = (
            prompt.groupby(
                ["dataset", "experiment_id", "model", "label_fraction", "prompt", "seed"],
                dropna=False,
            )[["dice", "iou", "hd95_norm", "hd95_px"]]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        prompt_table.columns = [
            "_".join(column).strip("_") if isinstance(column, tuple) else column
            for column in prompt_table.columns
        ]
        prompt_table["status"] = "complete"
    else:
        prompt_table = pd.DataFrame()
    if include_pending:
        pending = _pending_row()
        for column in prompt_table.columns:
            pending.setdefault(column, "")
        if prompt_table.empty:
            prompt_table = pd.DataFrame([pending])
        elif not (
            (prompt_table.get("dataset") == "isic")
            & (prompt_table.get("prompt") == "point")
            & (prompt_table.get("experiment_id") == "S2")
        ).any():
            prompt_table = pd.concat(
                [prompt_table, pd.DataFrame([pending])[prompt_table.columns]], ignore_index=True
            )
    prompt_table.to_csv(output / "prompt_sensitivity.csv", index=False)

    noise = frame[frame["experiment_id"] == "PN"].copy()
    if not noise.empty:
        noise["jitter_percent"] = (
            pd.Series(noise["prompt"]).str.extract(r"(\d+)", expand=False).astype(float)
        )
        noise.groupby(["dataset", "prompt", "jitter_percent", "seed"], dropna=False)[
            ["dice", "iou", "hd95_norm", "hd95_px"]
        ].agg(["mean", "std", "count"]).reset_index().to_csv(
            output / "prompt_noise.csv", index=False
        )
    else:
        pd.DataFrame(columns=["dataset", "prompt", "jitter_percent", "seed"]).to_csv(
            output / "prompt_noise.csv", index=False
        )


def _write_cross_site(frame: pd.DataFrame, output: Path) -> None:
    if "source_site" not in frame or "target_site" not in frame:
        pd.DataFrame().to_csv(output / "cross_site_chest.csv", index=False)
        return
    cross = frame[frame["source_site"].notna() & frame["target_site"].notna()].copy()
    if cross.empty:
        pd.DataFrame().to_csv(output / "cross_site_chest.csv", index=False)
        return
    table = (
        cross.groupby(["source_site", "target_site", "model", "seed"], dropna=False)[
            ["dice", "iou", "hd95_norm", "hd95_px"]
        ]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    table.columns = [
        "_".join(column).strip("_") if isinstance(column, tuple) else column
        for column in table.columns
    ]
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


def aggregate(kind: str, run_root: Path) -> dict:
    frames = _result_frames(run_root)
    if not frames:
        return {"status": "no completed result files"}
    frame = pd.concat(frames, ignore_index=True)
    output = run_root / "aggregate"
    output.mkdir(parents=True, exist_ok=True)
    pending_path = run_root / "results" / PENDING_RUN
    include_pending = not (
        pending_path.joinpath("summary.json").exists()
        and pending_path.joinpath("metrics_per_image.csv").exists()
    )
    _write_main_tables(frame, output, include_pending)
    _write_prompt_tables(frame, output, include_pending)
    _write_cross_site(frame, output)
    _write_audit(run_root, output)
    pd.DataFrame(_summary_rows(run_root)).to_csv(output / "efficiency.csv", index=False)
    failure_columns = [
        column
        for column in (
            "dataset",
            "image_id",
            "model",
            "label_fraction",
            "seed",
            "prompt",
            "dice",
            "hd95_norm",
            "pred_empty",
        )
        if column in frame
    ]
    frame.sort_values(["dice", "hd95_norm"], ascending=[True, False])[failure_columns].head(
        50
    ).to_csv(output / "failure_cases.csv", index=False)
    report = {
        "status": "done",
        "kind": kind,
        "rows": len(frame),
        "result_files": len(frames),
        "pending_runs": [PENDING_RUN] if include_pending else [],
        "output": str(output),
    }
    atomic_json(output / f"{kind}.json", report)
    return report
