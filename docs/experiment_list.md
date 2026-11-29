# Final experiment queue

This document is the source of truth for the queue. The registry generator expands each family row into seed and prompt runs. Every run writes a status file and keeps finished results intact.

The primary track uses frozen splits and nested training subsets. Frozen SAM is an interactive track. A prompt made from a ground truth mask is never treated as an automatic zero-label result.

| Experiment ID | Dataset | Model | Label fraction | Prompt | Seeds | Priority | Estimated A100 hours | Output |
| --- | --- | --- | ---: | --- | --- | --- | ---: | --- |
| A0 | all | data audit | 100% | none | 0 | MUST | 0 | dataset audit table |
| US | Kvasir, ISIC, chest | scratch U-Net | 10, 25, 50, 100% | none | 17 | MUST | 8 | main table and label curve |
| UP | Kvasir, ISIC, chest | ResNet-34 ImageNet U-Net | 10, 25, 50, 100% | none | 17 | MUST | 10 | main table and label curve |
| UR | Kvasir, ISIC, chest | ResNet-34 U-Net random init | 5, 10, 25, 50, 100% | none | 17 | MUST | 10 | pretraining control table |
| A1 | Kvasir, ISIC, chest | untrained SAM adapter (epoch 0) | 0% | noisy-box | 17 | MUST | 0.5 | audit of the epoch-0 checkpoint rule |
| AP | Kvasir, ISIC, chest | ResNet-34 U-Net (ImageNet) into frozen SAM | 5, 10, 25, 50, 100% | none (box from the U-Net mask) | 17 | MUST | 1 | automatic pipeline, partial prompts and cost model |
| S0 | Kvasir, ISIC, chest | frozen SAM ViT-B | 0% | box, point, noisy-box | 17 | MUST | 1 | prompt sensitivity figure |
| S1 | Kvasir, ISIC, chest | adapted SAM ViT-B | 10, 25, 50, 100% | noisy-box | 17 | MUST | 6 | main table and efficiency curve |
| S2 | Kvasir, ISIC, chest | adapted SAM ViT-B | 100% | box, point | 17 | SHOULD | 2 | prompt robustness panel |
| X1 | chest | ResNet-34 U-Net and adapted SAM | 100% | none or noisy-box | 17 | SHOULD | 3 | cross-site table |
| PN | Kvasir, ISIC, chest | frozen SAM ViT-B | 0% | noisy-box jitter 0, 5, 10, 20% | 17 | SHOULD | 1 | prompt-noise curve |
| EF | all | analysis of completed runs | n/a | none | 0 | SHOULD | 0 | efficiency table |
| FA | all | analysis of completed runs | n/a | none | 0 | SHOULD | 0 | fixed-rule failure panel |
| QF | all | analysis of completed runs | n/a | none | 0 | SHOULD | 0 | qualitative figure |
| B5 | Kvasir, ISIC, chest | scratch U-Net, ResNet-34 U-Net, adapted SAM | 5% | none or noisy-box | 17 | NICE | 4 | exploratory low-label curve |

The queue order is all MUST families first. SHOULD families follow. NICE runs are last. Within each family, the order is full labels first, then 10 percent, 25 percent, and 50 percent. The 5 percent extension is last.

The estimated total is 35 A100 hours. This is 25 hours for MUST, 6 hours for retained SHOULD work, and 4 hours for NICE. A 20 percent operational margin gives about 42 hours.

The study uses one seed by user decision. The seed is 17. Seed variance is a stated limitation. Paired tests and bootstrap intervals still use test images as the unit.

The deferred items are SAM ViT-L, MedSAM, mean-teacher semi-supervision, below 5 percent labels, and inter-observer analysis. They are not part of the queue because they need extra checkpoints, a different study design, or annotations that are not guaranteed by the supplied data.

## Machine-readable queue specification

```yaml
defaults:
  datasets: [kvasir, isic, chest]
  seeds: [17]
  fractions: [10, 25, 50, 100]
  run_root: /home/data/medseg_runs
families:
  - id: A0
    datasets: [all]
    model: audit
    fractions: [100]
    prompts: [none]
    seeds: [0]
    priority: MUST
    hours: 0
  - id: US
    datasets: [kvasir, isic, chest]
    model: unet_scratch
    fractions: [10, 25, 50, 100]
    prompts: [none]
    seeds: [17]
    priority: MUST
    hours: 8
  - id: UP
    datasets: [kvasir, isic, chest]
    model: unet_pretrained
    fractions: [10, 25, 50, 100]
    prompts: [none]
    seeds: [17]
    priority: MUST
    hours: 10
  - id: UR
    datasets: [kvasir, isic, chest]
    model: unet_random
    fractions: [5, 10, 25, 50, 100]
    prompts: [none]
    seeds: [17]
    priority: MUST
    hours: 10
  - id: A1
    datasets: [kvasir, isic, chest]
    model: sam_epoch0
    fractions: [0]
    prompts: [noisy_box]
    seeds: [17]
    priority: MUST
    hours: 0.5
  - id: AP
    datasets: [kvasir, isic, chest]
    model: unet_to_sam
    fractions: [5, 10, 25, 50, 100]
    prompts: [none]
    seeds: [17]
    priority: MUST
    hours: 1
  - id: S0
    datasets: [kvasir, isic, chest]
    model: sam_frozen
    fractions: [0]
    prompts: [box, point, noisy_box]
    seeds: [17]
    priority: MUST
    hours: 1
  - id: S1
    datasets: [kvasir, isic, chest]
    model: sam_adapted
    fractions: [10, 25, 50, 100]
    prompts: [noisy_box]
    seeds: [17]
    priority: MUST
    hours: 6
  - id: S2
    datasets: [kvasir, isic, chest]
    model: sam_adapted
    fractions: [100]
    prompts: [box, point]
    seeds: [17]
    priority: SHOULD
    hours: 2
  - id: X1
    datasets: [chest]
    model: cross_site
    fractions: [100]
    prompts: [none, noisy_box]
    seeds: [17]
    priority: SHOULD
    hours: 3
  - id: PN
    datasets: [kvasir, isic, chest]
    model: sam_noise
    fractions: [0]
    prompts: [jitter_0, jitter_5, jitter_10, jitter_20]
    seeds: [17]
    priority: SHOULD
    hours: 1
  - id: EF
    datasets: [all]
    model: efficiency
    fractions: [0]
    prompts: [none]
    seeds: [0]
    priority: SHOULD
    hours: 0
  - id: FA
    datasets: [all]
    model: failure_analysis
    fractions: [0]
    prompts: [none]
    seeds: [0]
    priority: SHOULD
    hours: 0
  - id: QF
    datasets: [all]
    model: qualitative
    fractions: [0]
    prompts: [none]
    seeds: [0]
    priority: SHOULD
    hours: 0
  - id: B5
    datasets: [kvasir, isic, chest]
    model: low_label
    fractions: [5]
    prompts: [none, noisy_box]
    seeds: [17]
    priority: NICE
    hours: 4
```

