from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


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
    output.sort(
        key=lambda row: (
            PRIORITY_ORDER[row["priority"]],
            row["family_index"],
            -row["label_fraction"],
            row["dataset"],
            row["model"],
            row["prompt"],
            row["seed"],
        )
    )
    for index, row in enumerate(output, 1):
        row["queue_index"] = index
    return output


def generate(docs: str | Path = REPO_ROOT / "docs/experiment_list.md", output: str | Path = REPO_ROOT / "configs/registry.yaml") -> list[dict]:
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
    print(f"generated {len(runs)} runs at {args.out}")


if __name__ == "__main__":
    main()

