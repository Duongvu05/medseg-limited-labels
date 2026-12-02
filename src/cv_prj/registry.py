"""Expands the run list in docs/experiment_list.md into configs/registry.yaml."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml
from loguru import logger

from .common import REPO_ROOT

PRIORITY_ORDER = {"MUST": 0, "SHOULD": 1, "NICE": 2}


def read_spec(path: str | Path) -> dict:
    text = Path(path).read_text()
    match = re.search(r"```yaml\s*(.*?)```", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No YAML queue block found in {path}")
    return yaml.safe_load(match.group(1))


def expand(spec: dict) -> list[dict]:
    output = []
    for family_index, family in enumerate(spec["families"]):
        datasets = family["datasets"]
        if datasets == ["all"]:
            datasets = ["all"]
        model_values = [family["model"]]
        if family["id"] == "B5":
            model_values = ["unet_scratch", "unet_pretrained", "sam_adapted"]
        for dataset in datasets:
            for model in model_values:
                prompts = family["prompts"]
                if family["id"] == "B5":
                    prompts = ["noisy_box" if model == "sam_adapted" else "none"]
                for fraction in family["fractions"]:
                    for prompt in prompts:
                        for seed in family["seeds"]:
                            run_id = f"{family['id']}__{dataset}__f{fraction}__p{prompt}__s{seed}"
                            if family["id"] == "B5" and model == "unet_pretrained":
                                # Scratch and pretrained U-Net share dataset, fraction and prompt.
                                # Give the pretrained run its own ID so both are queued and stored.
                                run_id = f"{family['id']}__{dataset}__f{fraction}__p{prompt}__munet_pretrained__s{seed}"
                            output.append(
                                {
                                    "run_id": run_id,
                                    "experiment_id": family["id"],
                                    "dataset": dataset,
                                    "model": model,
                                    "label_fraction": int(fraction),
                                    "prompt": prompt,
                                    "seed": int(seed),
                                    "priority": family["priority"],
                                    "family_index": family_index,
                                    "estimated_family_hours": family["hours"],
                                }
                            )

    def order(row: dict) -> tuple:
        if row["priority"] != "MUST":
            return (PRIORITY_ORDER[row["priority"]], row["family_index"], row.get("queue_index", 0))
        if row["experiment_id"] == "A0":
            stage = 0
        elif row["experiment_id"] == "US" and row["label_fraction"] == 100 and row["seed"] == 17:
            stage = 1
        elif row["experiment_id"] == "UP" and row["label_fraction"] == 100 and row["seed"] == 17:
            stage = 2
        elif row["experiment_id"] == "S0":
            stage = 3
        elif row["label_fraction"] == 100:
            stage = 4
        else:
            stage = {10: 5, 25: 6, 50: 7}.get(row["label_fraction"], 8)
        model_order = {
            "unet_scratch": 0,
            "unet_pretrained": 1,
            "unet_random": 1,
            "sam_adapted": 2,
            "sam_frozen": 3,
            "sam_epoch0": 3,
            "unet_to_sam": 3,
        }
        prompt_order = {"none": 0, "box": 1, "point": 2, "noisy_box": 3}
        seed_order = {17: 0, 29: 1, 43: 2, 0: 0}
        return (
            PRIORITY_ORDER[row["priority"]],
            stage,
            model_order.get(row["model"], 9),
            row["dataset"],
            prompt_order.get(row["prompt"], 9),
            seed_order.get(row["seed"], row["seed"]),
        )

    output.sort(key=order)
    for index, row in enumerate(output, 1):
        row["queue_index"] = index
    return output


def generate(
    docs: str | Path = REPO_ROOT / "docs/experiment_list.md",
    output: str | Path = REPO_ROOT / "configs/registry.yaml",
) -> list[dict]:
    registry = expand(read_spec(docs))
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump({"runs": registry}, sort_keys=False))
    target.with_suffix(".json").write_text(__import__("json").dumps({"runs": registry}, indent=2))
    return registry


def load_registry(path: str | Path = REPO_ROOT / "configs/registry.yaml") -> list[dict]:
    with Path(path).open() as handle:
        return yaml.safe_load(handle)["runs"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", default=str(REPO_ROOT / "docs/experiment_list.md"))
    parser.add_argument("--out", default=str(REPO_ROOT / "configs/registry.yaml"))
    args = parser.parse_args()
    runs = generate(args.docs, args.out)
    logger.info(f"generated {len(runs)} runs at {args.out}")


if __name__ == "__main__":
    main()
