# Limited label medical segmentation study

This repository runs the frozen split and limited label segmentation study described in `docs/experiment_plan.tex`. The final queue is in `docs/experiment_list.md`.

## Installation

This project is managed by [uv](https://github.com/astral-sh/uv).

```bash
uv sync
uv run python -m cv_prj registry
```

## Usage

```bash
uv run python -m cv_prj prepare
uv run python -m cv_prj smoke
uv run python -m cv_prj queue --workers 2
```

Persistent data and results are kept outside the repository under `/home/data/medseg_data` and `/home/data/medseg_runs`. The queue is resumable. It skips a run only when its summary file exists.

## Development

Run tests with:

```bash
uv run pytest
```
