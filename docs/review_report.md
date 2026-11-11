# Methodology review and queue decision

## Review scope

This review applies the academic paper reviewer methodology focus to the full experiment plan. The simulated panel includes an editor in chief, three peer reviewers, and a devil's advocate. The study is treated as a six to eight page conference report about annotation efficiency in medical image segmentation. The panel evaluates internal validity, external validity, reproducibility, statistical evidence, and report completeness.

## Reviewer configuration

The editor is calibrated as an applied computer vision editor who expects a clean empirical question and complete evidence.

Reviewer 1 is a medical imaging methods reviewer. This reviewer focuses on split integrity, supervision parity, metrics, uncertainty, and reproducibility.

Reviewer 2 is a segmentation domain reviewer. This reviewer focuses on the meaning of the three datasets, prompt provenance, model assumptions, and practical interpretation.

Reviewer 3 is a cross domain reviewer. This reviewer focuses on domain shift, efficiency, failure modes, and whether the evidence supports transfer beyond one image type.

The devil's advocate is assigned to challenge the central annotation efficiency claim. This reviewer looks for leakage, hidden supervision, unfair model comparisons, selective reporting, and claims that could be explained by prompt quality rather than label efficiency.

## Simulated editor in chief review

### Strengths

The plan has a focused question. It separates an interactive SAM result from automatic supervised training. It uses nested label fractions and three seeds. It retains per-image metrics and plans paired uncertainty analysis. The three domains give a useful variation in image appearance and sample size.

### Major concerns

The original matrix is a family description rather than a complete run registry. Every dataset, fraction, seed, prompt, and optional extension must expand into a stable run identity. Failed runs must remain visible.

The primary report needs a clear hierarchy. Scratch U-Net, pretrained U-Net, and adapted SAM should form the supervised track. Frozen SAM should be a separate interactive track. Oracle prompts must never be described as a zero-label automatic method.

The optional work could consume the budget without improving the main claim. Extensions should be admitted only when they answer a prespecified question and have a complete implementation path.

### Decision

Major revision before execution. The revised queue should include the full core matrix, cross-site chest evaluation, prompt noise sensitivity, efficiency measurements, failure analysis, qualitative figures, and the 5 percent label tail. ViT-L, MedSAM, and mean-teacher training should remain explicitly out of scope for this report. They are valuable follow-up studies but are not required to establish the planned claim.

## Simulated reviewer 1. Methodology and statistics

### Strengths

The plan correctly freezes the split before test evaluation. The nested subsets make learning curves interpretable. The test unit is the image rather than a pooled pixel count. The proposed paired permutation tests and paired bootstrap intervals match the paired test-image design.

### Major issues and required actions

1. Group leakage must be checked before any split is accepted. The manifest must retain exact SHA1 and perceptual hash values. Group identifiers must be explicit even when they are a fallback image identifier.

2. The label subset sampler must be deterministic and nested within each dataset and site. The manifest must show that no validation or test image enters a training subset.

3. The SAM prompt simulator must save prompt coordinates and jitter values. A result made from a test mask must be named interactive or oracle prompted in every output.

4. Checkpoint selection must use validation Dice only. Test predictions must be generated once from the selected checkpoint. The queue must never replace a finished result silently.

5. HD95 and ASSD require explicit empty-mask behavior. Synthetic mask tests must cover perfect overlap, disjoint masks, empty prediction, and empty reference cases.

6. The registry must include all seed level runs. A family estimate is not enough for reproducibility.

### Required figures and tables

The report needs a dataset audit table, a main mean and standard deviation table, an annotation curve with all fractions, a prompt sensitivity figure, and a qualitative failure panel. A statistical appendix should report paired differences, raw and Holm corrected p values, bootstrap intervals, and the number of test images.

### Recommendation

Acceptable after the required controls are implemented. The reviewer supports the 5 percent tail only after the core full data comparison is complete.

## Simulated reviewer 2. Segmentation domain

### Strengths

Kvasir, ISIC, and chest radiographs represent different object appearance and scale regimes. The plan acknowledges that SAM prompts derived from masks simulate user interaction. The primary target uses both overlap and boundary quality.

### Major issues and required actions

The pooled chest result must preserve the Montgomery and Shenzhen site labels. A model can look stable after pooling while failing on one site. The cross-site test should therefore run in both directions when sample counts permit.

The point prompt must define how positive and negative points are sampled. The negative point must be outside the mask and inside the image. Noisy boxes need fixed jitter magnitudes and saved random seeds. The prompt-noise sweep should test the primary noisy box at more than one magnitude.

The report must list the exact SAM checkpoint, input transform, trainable components, and parameter counts. Adapted SAM must not be merged with frozen SAM in the main ranking.

### Required figures and tables

Use one prompt panel that overlays the box or points on the input. Add a failure panel with one small object case, one boundary leakage case, one empty prediction, and one site shift case when available. The main table should label all tracks and should not use a single rank ordering for interactive and supervised methods.

### Recommendation

The core matrix is sufficient for a strong course report if prompt provenance and site analysis are visible. Cross-site testing is worth the extra cost.

## Simulated reviewer 3. Cross domain and practical relevance

### Strengths

The plan does not claim clinical validation. It includes inference time, memory, parameter count, and checkpoint size as practical measurements. It recognizes that external pretraining changes the fairness interpretation.

### Major issues and required actions

The study needs a clear distinction between mask label efficiency and interaction efficiency. Frozen SAM with an oracle box can be useful as an interactive upper bound but does not answer how many masks are required for automatic inference. The report should use separate captions and separate colors for these tracks.

The practical story is incomplete without failure analysis. Aggregate Dice can hide an empty mask or a severe boundary failure. Save per-image predictions and rank cases by paired model difference.

The cross-site chest test is more informative than a large model extension. A ViT-L extension would mostly answer whether a bigger model is better under a different external prior. It is not necessary for the primary question.

### Required figures and tables

Include a compact efficiency table with wall time, peak memory, trainable parameters, and checkpoint size. Include a qualitative panel selected by a fixed rule from saved per-image metrics, not by visual preference.

### Recommendation

Run cross-site chest, prompt noise, efficiency, and failure analyses. Defer semi-supervision because it changes the learning problem and would require a matched unlabeled pool and another baseline.

## Simulated devil's advocate review

### Strongest counter argument

The apparent advantage of adapted SAM could be caused by the ground truth mask being used to construct the box prompt during training and evaluation. The U-Net models receive only the image, while SAM receives a spatial hint that identifies the target. The low-label comparison could therefore measure prompt quality and external pretraining rather than label efficiency. A second counter argument is that three carefully selected public datasets do not establish general medical utility. A third is that a target of Dice 0.80 and normalized HD95 0.05 may be reached by one dataset and impossible for another. If the report uses one target without showing full curves, the threshold can become a hidden source of selective reporting.

### Critical issues

1. Interactive SAM must not be ranked with automatic segmentation. The prompt provenance must appear in the registry, metric files, tables, and figures.

2. Adapted SAM must have a no-prompt supervised comparator. U-Net scratch and pretrained U-Net provide that comparator, but the report must state that the adapted SAM still uses a mask-derived noisy box during inference.

3. The prompt-noise distribution must be frozen before test evaluation. Otherwise the prompt simulator becomes an unreported test-time tuning mechanism.

### Major issues

The 5 percent extension can produce unstable results on the small chest set. It must be labeled exploratory and must not replace the four planned fractions. Cross-site chest failure could invalidate a pooled generalization claim. The report must retain site-specific results.

### Ignored alternatives

A fully automatic SAM pipeline with a separate detector would answer a different question. A fully supervised MedSAM comparison would also answer a different question. Neither is required for the present claim.

### Recommendation

Proceed only with explicit track separation, saved prompts, frozen splits, complete run accounting, and an uncertainty statement for the small chest test sets.

## Consolidated decision

The project is methodologically complete enough for execution after the following changes.

### MUST core matrix

- Data audit and frozen split manifests for Kvasir, ISIC, and pooled chest.
- Scratch U-Net, pretrained ResNet-34 U-Net, and noisy-box adapted SAM.
- Fractions of 10, 25, 50, and 100 percent.
- Seeds 17, 29, and 43 for every trainable run.
- Frozen SAM ViT-B with box, point, and noisy-box prompts.
- Per-image Dice, IoU, HD95 in pixels, normalized HD95, ASSD, sensitivity, and precision.
- Paired permutation tests, bootstrap confidence intervals, and Holm correction.
- Smoke tests, checkpoint reload tests, prompt coordinate tests, and reproducible status files.

### SHOULD items retained

- Cross-site chest evaluation in both train to test directions when possible.
- Adapted SAM box and point sensitivity at 100 percent.
- Prompt-noise sweep with zero, 5, 10, and 20 percent box perturbation.
- Efficiency measurements.
- Fixed-rule failure-case analysis.
- Qualitative overlays for representative successes and failures.

### NICE item retained

- The 5 percent label tail for all three supervised models and all three datasets. It is exploratory and is reported after the core table is locked.

### NICE items deferred

SAM ViT-L is deferred because it requires a separate checkpoint and substantially higher memory. MedSAM is deferred because its medical pretraining changes the external prior and must be a separately powered comparison. Mean-teacher semi-supervision is deferred because it changes the question to unlabeled data utilization and needs a matched unlabeled baseline. Below 5 percent labels and inter-observer analysis are deferred because the released data do not guarantee multiple annotations and the small chest sets would be dominated by variance.

## Budget decision

The queued families require about 107 A100 GPU hours before contingency. The core matrix is about 77 hours. The retained SHOULD work adds about 18 hours. The 5 percent tail adds about 12 hours. Analysis-only items add no material GPU cost. A 20 percent operational margin gives about 128 hours. This fits the requested one to two week window if jobs are resumable and the slow raw data are converted to cached arrays before training.

## Stopping rules

Stop optional work if the split manifest changes, metric synthetic tests fail, the three-seed full-data core is incomplete, or prompt provenance cannot be reproduced. These are validity failures. They are not scheduling delays.

