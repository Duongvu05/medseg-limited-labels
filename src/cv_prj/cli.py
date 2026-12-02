"""Command line entry point. Run ``python -m cv_prj --help`` for the commands."""

from __future__ import annotations

import argparse
import json

from loguru import logger

from .common import REPO_ROOT, RUN_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(prog="medseg")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument(
        "--datasets", default="kvasir,isic,chest", help="Comma separated datasets to prepare"
    )
    sub.add_parser("smoke")
    registry = sub.add_parser("registry")
    registry.add_argument("--docs", default=str(REPO_ROOT / "docs/experiment_list.md"))
    registry.add_argument("--out", default=str(REPO_ROOT / "configs/registry.yaml"))
    queue = sub.add_parser("queue")
    queue.add_argument("--registry", default=str(REPO_ROOT / "configs/registry.yaml"))
    queue.add_argument("--workers", type=int, default=2)
    queue.add_argument("--only", default="", help="Comma separated experiment IDs to run")
    run = sub.add_parser("run")
    run.add_argument("run_id")
    sub.add_parser("aggregate", help="Tables from the per-run result files")
    sub.add_parser("budget", help="Epoch 0 audit, pipeline, partial prompt and workload tables")
    sub.add_parser("figures", help="Single-column report charts")
    args = parser.parse_args()
    if args.command == "prepare":
        from .data import prepare_all

        datasets = tuple(name for name in args.datasets.split(",") if name)
        logger.info(json.dumps(prepare_all(datasets), indent=2))
    elif args.command == "smoke":
        from .smoke import run_smoke

        logger.info(json.dumps(run_smoke(), indent=2))
    elif args.command == "registry":
        from .registry import generate

        logger.info(f"generated {len(generate(args.docs, args.out))} runs")
    elif args.command == "queue":
        from .queue import run_queue

        logger.info(
            json.dumps(
                run_queue(
                    args.registry, args.workers, [item for item in args.only.split(",") if item]
                ),
                indent=2,
            )
        )
    elif args.command == "run":
        from .registry import load_registry
        from .runner import run_one

        cfg = next(row for row in load_registry() if row["run_id"] == args.run_id)
        logger.info(json.dumps(run_one(cfg), indent=2, default=str))
    elif args.command == "aggregate":
        from .aggregate import aggregate

        logger.info(json.dumps(aggregate("all", RUN_ROOT), indent=2))
    elif args.command == "budget":
        from .budget import main as budget_main

        budget_main()
    elif args.command == "figures":
        from .report_charts import main as figures_main

        figures_main()


if __name__ == "__main__":
    main()
