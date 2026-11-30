# Limited-label medical segmentation

Annotation budgets for medical image segmentation. The study compares automatic U-Nets with prompt-guided SAM on Kvasir-SEG, ISIC 2018 and chest X-ray (Montgomery and Shenzhen), with nested label fractions of 5, 10, 25, 50 and 100 percent and a frozen train, validation and test split.

The paper is in `report/main.tex`. The experiment plan is in `docs/experiment_plan.tex` and the run list is in `docs/experiment_list.md`.

## Models and tracks

| Name | Model | Track |
|---|---|---|
| US | custom DoubleConv U-Net, random init | automatic |
| UR | ResNet-34 U-Net, random init | automatic |
| UP | ResNet-34 U-Net, ImageNet init | automatic |
| S0 | frozen SAM ViT-B with a box, noisy box or point pair | prompt-guided |
| S1, S2 | SAM with trained prompt encoder and mask decoder | prompt-guided |
| AP | UP mask, then its box, then frozen SAM (no reference mask at test time) | automatic pipeline |
| A1 | audit of the untrained adapter (epoch 0) | audit |

UR and UP share the architecture and training recipe. Their only difference is the encoder initialization. All SAM prompts are derived from the reference mask.

## Installation

The project is managed with [uv](https://github.com/astral-sh/uv) and needs Python 3.12.

```bash
uv sync
```

## Data and paths

Raw data, the SAM checkpoint and run outputs stay outside version control. Point the code to them with environment variables.

| Variable | Default | Content |
|---|---|---|
| `MEDSEG_DATA` | `./data` | raw datasets, prepared caches and `checkpoints/` |
| `MEDSEG_RUNS` | `./runs` | per-run results, logs and status files |
| `SAM_CHECKPOINT` | `$MEDSEG_DATA/checkpoints/sam_vit_b_01ec64.pth` | SAM ViT-B weights |

## Repository layout

```
src/cv_prj/
  cli.py               command line entry point (python -m cv_prj <command>)
  common.py            paths, seeds, shared constants and small helpers
  data.py              dataset preparation, frozen split and nested subsets
  models.py            U-Nets, SAM loading, prompts and the SAM adapter
  runner.py            training and evaluation of one run
  pipeline.py          epoch 0 audit and the U-Net to SAM pipeline
  registry.py          expands docs/experiment_list.md into configs/registry.yaml
  queue.py             resumable queue that launches the runs on one GPU
  aggregate.py         tables from per-run results
  budget.py            audit, pipeline, partial prompting and workload tables
  report_charts.py     single-column charts and appendix tables for the paper
  inference_figures.py qualitative figures
  smoke.py             quick checks of the pipeline
configs/               generated run registry
docs/                  plan, run list, review notes
results/runs/          per-run summaries and per-image metrics used by the paper
results/aggregate/     tables written by the analysis commands
report/                LaTeX paper, figures and bibliography
tests/                 unit tests
```

## Running the experiments

```bash
uv run python -m cv_prj prepare            # build caches and the frozen split
uv run python -m cv_prj registry           # regenerate configs/registry.yaml
uv run python -m cv_prj queue --workers 1  # run everything, resumable
uv run python -m cv_prj queue --only UR,AP --workers 1
uv run python -m cv_prj run UR__kvasir__f10__pnone__s17
```

A run is skipped when its `summary.json` exists. On a GPU in exclusive compute mode use one worker.

## Reproducing the tables and figures of the paper

The per-run summaries and per-image metrics that the paper uses are in `results/runs/`. The commands below need only these files and `results/aggregate/`.

| Output in the paper | Command | Reads | Writes |
|---|---|---|---|
| Figures `efficiency`, `pretraining_gap`, `prompts`, `auto_pipeline`, `partial_prompt`, `workload`, `cross_site` | `uv run python -m cv_prj figures` | `results/aggregate/main_table.csv`, `results/runs/`, `results/aggregate/budget/` | `report/figures/*.pdf` |
| Table I (full-label Dice, IoU, HD95) | `uv run python -m cv_prj figures` | `results/aggregate/inference/main_table_compact.csv`, `results/runs/` | `report/main_table.tex` |
| Appendix table (Dice at every label fraction) | `uv run python -m cv_prj figures` | `results/aggregate/main_table.csv`, `results/runs/` | `report/appendix_tables.tex` |
| Epoch 0 audit, pipeline, partial prompting and workload tables | `uv run python -m cv_prj budget` | `results/runs/` | `results/aggregate/budget/*.csv` |
| Main tables from raw per-image results | `MEDSEG_RUNS=<full runs> uv run python -m cv_prj aggregate` | `<runs>/results/*/metrics_per_image.csv` | `<runs>/aggregate/*.csv` |
| Qualitative figures | `MEDSEG_RUNS=<full runs> uv run python -m cv_prj.inference_figures` | saved predictions | `report/figures/inference_*.pdf` |
| Architecture figures | edit the `.drawio` files in `report/figures/arch/` | | `report/figures/arch/*.pdf` |
| The PDF | `cd report && latexmk -pdf main.tex` | | `report/main.pdf` |

The UR runs at 5 percent labels on chest and ISIC use a longer run stopped by hand. Their values are in `results/aggregate/ur/ur_5pct_convergence.csv` and the charts read them from there.

## Tests and lint

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```
