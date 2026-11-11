from __future__ import annotations

import argparse
import contextlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .common import RUN_ROOT, REPO_ROOT
from .registry import load_registry
from .runner import run_one


def _log_path(cfg: dict) -> Path:
    path = RUN_ROOT / "logs" / f"{cfg['run_id']}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _execute(cfg: dict) -> tuple[str, str]:
    path = _log_path(cfg)
    with path.open("a") as handle, contextlib.redirect_stdout(handle), contextlib.redirect_stderr(handle):
        try:
            result = run_one(cfg)
            print(json.dumps({"run_id": cfg["run_id"], "status": "done", "result": result}, default=str))
            return cfg["run_id"], "done"
        except Exception as error:
            print(repr(error))
            return cfg["run_id"], "failed"


def run_queue(registry_path: str | Path = REPO_ROOT / "configs/registry.yaml", workers: int = 2) -> dict:
    registry = load_registry(registry_path)
    completed = []
    failed = []
    small_models = {"sam_frozen", "sam_noise", "efficiency", "failure_analysis", "qualitative"}
    index = 0
    while index < len(registry):
        current = registry[index]
        if current["model"] in small_models:
            batch = []
            while index < len(registry) and registry[index]["model"] in small_models and len(batch) < workers:
                batch.append(registry[index])
                index += 1
            with ThreadPoolExecutor(max_workers=min(workers, len(batch))) as pool:
                futures = [pool.submit(_execute, cfg) for cfg in batch]
                for future in as_completed(futures):
                    run_id, status = future.result()
                    (completed if status == "done" else failed).append(run_id)
        else:
            run_id, status = _execute(current)
            index += 1
            (completed if status == "done" else failed).append(run_id)
    summary = {"total": len(registry), "done": len(completed), "failed": len(failed), "failed_run_ids": failed}
    (RUN_ROOT / "queue_summary.json").parent.mkdir(parents=True, exist_ok=True)
    (RUN_ROOT / "queue_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", default=str(REPO_ROOT / "configs/registry.yaml"))
    parser.add_argument("--workers", type=int, default=int(os.environ.get("MEDSEG_QUEUE_WORKERS", "2")))
    args = parser.parse_args()
    print(json.dumps(run_queue(args.registry, args.workers), indent=2))


if __name__ == "__main__":
    main()

