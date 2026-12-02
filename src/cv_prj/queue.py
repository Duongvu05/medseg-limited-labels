"""Resumable queue that launches the runs of the registry on one GPU."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from loguru import logger

from .common import REPO_ROOT, RUN_ROOT, atomic_json
from .registry import load_registry

HEADROOM_MB = int(os.environ.get("MEDSEG_GPU_HEADROOM_MB", "4096"))
MAX_RETRIES = int(os.environ.get("MEDSEG_MAX_RETRIES", "2"))
DEFAULT_ESTIMATES_MB = {
    "audit": 0,
    "efficiency": 0,
    "failure_analysis": 0,
    "qualitative": 0,
    "unet_scratch": 6500,
    "unet_pretrained": 6500,
    "unet_random": 6500,
    "sam_adapted": 8000,
    "sam_frozen": 8000,
    "sam_noise": 8000,
    "cross_site": 6500,
    "sam_epoch0": 8000,
    "unet_to_sam": 8000,
}


def _log_path(cfg: dict) -> Path:
    path = RUN_ROOT / "logs" / f"{cfg['run_id']}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _summary_path(cfg: dict) -> Path:
    return RUN_ROOT / "results" / cfg["run_id"] / "summary.json"


def _status_path(cfg: dict) -> Path:
    return RUN_ROOT / "status" / f"{cfg['run_id']}.json"


def _live_run_ids(registry: list[dict]) -> set[str]:
    try:
        result = subprocess.run(
            ["ps", "-eo", "args="], check=True, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    return {
        cfg["run_id"]
        for cfg in registry
        if any(f"cv_prj run {cfg['run_id']}" in line for line in result.stdout.splitlines())
    }


def _write_pending(cfg: dict, live_run_ids: set[str]) -> None:
    path = _status_path(cfg)
    if path.exists():
        try:
            status = json.loads(path.read_text()).get("status")
        except (OSError, ValueError):
            status = None
        if status == "done" or (
            status == "running" and (_summary_path(cfg).exists() or cfg["run_id"] in live_run_ids)
        ):
            return
    atomic_json(
        path, {"run_id": cfg["run_id"], "queue_index": cfg.get("queue_index"), "status": "pending"}
    )


def _gpu_free_mb() -> int | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return int(result.stdout.strip().splitlines()[0])
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _estimates() -> dict[str, int]:
    path = RUN_ROOT / "smoke_gpu_memory.json"
    try:
        measured = json.loads(path.read_text()).get("peak_allocated_mb", {})
    except (OSError, ValueError, AttributeError):
        measured = {}
    estimates = dict(DEFAULT_ESTIMATES_MB)
    for kind, value in measured.items():
        estimates[kind] = max(estimates.get(kind, 0), int(float(value) * 1.25))
    return estimates


def _estimate_mb(cfg: dict, estimates: dict[str, int]) -> int:
    return estimates.get(cfg["model"], 5000)


def _launch(cfg: dict, estimates: dict[str, int]) -> subprocess.Popen:
    log = _log_path(cfg)
    handle = log.open("a")
    handle.write(f"\nQUEUE_LAUNCH {time.time()} estimate_mb={_estimate_mb(cfg, estimates)}\n")
    handle.flush()
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(
        [sys.executable, "-m", "cv_prj", "run", cfg["run_id"]],
        cwd=REPO_ROOT,
        env=environment,
        stdout=handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    handle.close()
    return process


def _write_queue_summary(
    total: int, done: int, failed: int, active: dict, pending: list[dict]
) -> None:
    atomic_json(
        RUN_ROOT / "queue_summary.json",
        {
            "total": total,
            "done": done,
            "failed": failed,
            "active": sorted(active),
            "pending": len(pending),
            "updated_at": time.time(),
            "headroom_mb": HEADROOM_MB,
        },
    )


def run_queue(
    registry_path: str | Path = REPO_ROOT / "configs/registry.yaml",
    workers: int = 8,
    only: list[str] | None = None,
) -> dict:
    registry = load_registry(registry_path)
    if only:
        registry = [cfg for cfg in registry if cfg["experiment_id"] in only]
    live_run_ids = _live_run_ids(registry)
    for cfg in registry:
        _write_pending(cfg, live_run_ids)
    pending = [
        cfg
        for cfg in registry
        if not _summary_path(cfg).exists() and cfg["run_id"] not in live_run_ids
    ]
    active: dict[str, tuple[dict, subprocess.Popen | None]] = {
        cfg["run_id"]: (cfg, None) for cfg in registry if cfg["run_id"] in live_run_ids
    }
    failed: list[str] = []
    attempts: dict[str, int] = {}
    done = sum(_summary_path(cfg).exists() for cfg in registry)
    estimates = _estimates()
    last_launch = 0.0
    last_adopt_check = 0.0
    while pending or active:
        adopted_live: set[str] | None = None
        if (
            any(process is None for _, process in active.values())
            and time.time() - last_adopt_check > 60
        ):
            adopted_live = _live_run_ids(registry)
            last_adopt_check = time.time()
        for run_id, (cfg, process) in list(active.items()):
            if process is None:
                if _summary_path(cfg).exists():
                    active.pop(run_id)
                    done += 1
                elif adopted_live is not None and run_id not in adopted_live:
                    # Adopted run died without a summary. Free its slot and retry it.
                    active.pop(run_id)
                    attempts[run_id] = attempts.get(run_id, 0) + 1
                    if attempts[run_id] <= MAX_RETRIES:
                        pending.append(cfg)
                    else:
                        failed.append(run_id)
                continue
            code = process.poll()
            if code is None:
                continue
            active.pop(run_id)
            if code == 0 and _summary_path(cfg).exists():
                done += 1
            else:
                attempts[run_id] = attempts.get(run_id, 0) + 1
                if attempts[run_id] <= MAX_RETRIES:
                    pending.append(cfg)
                else:
                    failed.append(run_id)
        launched = False
        while pending and len(active) < max(1, workers):
            if time.time() - last_launch < 10:
                break
            cfg = pending[0]
            if _summary_path(cfg).exists():
                pending.pop(0)
                done += 1
                continue
            free_mb = _gpu_free_mb()
            needed_mb = _estimate_mb(cfg, estimates) + HEADROOM_MB
            if free_mb is not None and free_mb < needed_mb:
                break
            pending.pop(0)
            active[cfg["run_id"]] = (cfg, _launch(cfg, estimates))
            last_launch = time.time()
            launched = True
        _write_queue_summary(len(registry), done, len(failed), active, pending)
        if active or pending:
            time.sleep(5 if launched else 15)
    summary = {
        "total": len(registry),
        "done": done,
        "failed": len(failed),
        "failed_run_ids": failed,
    }
    atomic_json(RUN_ROOT / "queue_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", default=str(REPO_ROOT / "configs/registry.yaml"))
    parser.add_argument(
        "--workers", type=int, default=int(os.environ.get("MEDSEG_QUEUE_WORKERS", "8"))
    )
    parser.add_argument("--only", default="", help="Comma separated experiment IDs to run")
    args = parser.parse_args()
    only = [item for item in args.only.split(",") if item]
    logger.info(json.dumps(run_queue(args.registry, args.workers, only), indent=2))


if __name__ == "__main__":
    main()
