# Experiment run status

The queue is running unattended on the A100 pod.

The pod uses port 2225.

The repository path is `/home/data/medseg-limited-labels`.

The persistent run path is `/home/data/medseg_runs`.

## Queue

The registry contains 78 runs.

There are 46 MUST runs.

There are 23 SHOULD runs.

There are 9 NICE runs.

The study uses one seed by user decision.

The seed is 17 for US, UP, S0, S1, S2, X1, PN, and B5.

Seed variance is a stated limitation.

The queue maximum is 8 worker processes.

The queue uses current GPU free memory before each launch.

The queue keeps 4096 MB headroom.

The queue waits when free memory is below the next run estimate.

Each training process uses 8 DataLoader workers.

The current snapshot has 77 completed runs, 1 active run, and 0 pending runs.

The active run is `S2__isic__f100__ppoint__s17`. The user requested that this run be deferred while all other runs finish. It is marked pending in the aggregate tables and figures until its result is available.

The first final aggregation has completed. It produced the main table, annotation efficiency curves, prompt sensitivity curves, prompt noise curves, cross-site chest table, efficiency table, fixed-rule failure panel, qualitative figure, and paired tests with bootstrap intervals and Holm correction. The outputs are under `results/aggregate` in the local repository.

The report draft is under `report`. It compiles to six IEEE conference pages. It reports the pending ISIC adapted-SAM point cell explicitly. The report must be regenerated after the active run finishes.

The queue log is `/home/data/medseg_runs/queue.log`.

The status files are in `/home/data/medseg_runs/status`.

The per-run logs are in `/home/data/medseg_runs/logs`.

## Raw manifest audit

The final frozen manifest has 5398 rows.

| Dataset | Split | Site | Count |
| --- | --- | --- | ---: |
| Kvasir-SEG | train | kvasir | 704 |
| Kvasir-SEG | val | kvasir | 162 |
| Kvasir-SEG | test | kvasir | 134 |
| ISIC 2018 | train | isic | 2594 |
| ISIC 2018 | val | isic | 100 |
| ISIC 2018 | test | isic | 1000 |
| Chest | train | montgomery | 96 |
| Chest | train | shenzhen | 405 |
| Chest | val | montgomery | 21 |
| Chest | val | shenzhen | 79 |
| Chest | test | montgomery | 21 |
| Chest | test | shenzhen | 82 |

Kvasir-SEG has 1000 pairs.

Chest has 704 pairs.

Chest includes 138 Montgomery pairs and 566 Shenzhen pairs.

ISIC has 2594 train pairs, 100 validation pairs, and 1000 test pairs.

Duplicate checks are stored in `manifests/duplicate_report.csv`.

Nested label manifests are stored in `manifests`.

Cached resized pairs are stored under `/home/data/medseg_data/prepared`.

## Smoke test

The ten-image smoke test passed for Kvasir-SEG.

The ten-image smoke test passed for ISIC 2018.

The ten-image smoke test passed for Chest.

Alignment passed.

Inverse resize passed.

Prompt coordinates passed.

Synthetic metric checks passed.

Checkpoint reload passed.

The report is `docs/smoke_test.json`.

Peak allocated memory was 6123 MB for scratch U-Net.

Peak allocated memory was 3748 MB for pretrained U-Net.

Peak allocated memory was 484 MB for the SAM decoder step.

The memory probe report is `/home/data/medseg_runs/smoke_gpu_memory.json`.

## How to check progress

Run the following command from the worker.

```bash
ssh -p 2225 root@localhost 'cat /home/data/medseg_runs/queue_summary.json'
```

Check GPU activity with this command.

```bash
ssh -p 2225 root@localhost 'nvidia-smi'
```

Follow the queue log with this command.

```bash
ssh -p 2225 root@localhost 'tail -f /home/data/medseg_runs/queue.log'
```

Inspect one run with these commands.

```bash
ssh -p 2225 root@localhost 'cat /home/data/medseg_runs/status/US__chest__f100__pnone__s17.json'
ssh -p 2225 root@localhost 'tail -f /home/data/medseg_runs/logs/US__chest__f100__pnone__s17.log'
```

## How to relaunch after a pod restart

Only `/home/data` survives a pod restart.

Run the following commands after reconnecting.

```bash
ssh -p 2225 root@localhost
cd /home/data/medseg-limited-labels
git pull --ff-only
nohup bash -c 'export PATH=/home/data/.local/bin:$PATH; export MEDSEG_QUEUE_WORKERS=8; export MEDSEG_NUM_WORKERS=8; cd /home/data/medseg-limited-labels; .venv/bin/python -u -m cv_prj queue --workers 8 > /home/data/medseg_runs/queue.log 2>&1' > /home/data/medseg_runs/queue.nohup 2>&1 < /dev/null &
disown
```

The runner skips completed summaries.

The runner requeues stale running statuses when their process is absent.

The runner preserves completed results.

## Deviations

The user changed the study to one seed.

Aggregation reports single-seed values.

Paired permutation tests remain at 10000 swaps.

Paired bootstrap intervals remain at 10000 resamples.

The first parallel launch briefly overfilled GPU memory before peak usage became visible.

Two pretrained U-Net runs and two frozen SAM runs failed during that initial overfill.

The queue supervisor was restarted with live free-memory gating and a ten second launch cooldown.

Those failed runs remain pending for retry.

The first preparation attempt reached the audited cache counts but failed during manifest serialization.

The field mismatch was fixed and preparation was rerun successfully.

The other project process and the GPU keepalive were not stopped or modified.
