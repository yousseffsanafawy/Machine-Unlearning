# Forget Me | Team handoff for Youssef

**Phase 3, Sprint 2 · Official evaluation complete**

The team has trained all 63 models needed for this study. The [final report](../results/03_final_evaluation/README.md) measures their behavior on held-out images. Do not repeat tuning or training. The validation snapshots below and the evaluator tests address different questions.

## What we completed

| Work | Evidence | Decision |
|---|---|---|
| Dataset audit and duplicate repair | [Audit](DATA_AUDIT.md) · [Split protocol](DATA_PROTOCOL.md) | 62 identities, 3,023 images, five fixed deletion targets |
| Original and Retrain baselines | [Pilot report](gpu_pilot_report.md) · [Model settings](../configs/model/resnet18.yaml) | Compare each method to a target-excluded reference from the same seed |
| Experiment 01 | [P25, seed 0](../results/01_p25_seed0_validation/README.md) | Nine tuning trials produced 36 validation candidates. Gate 2 fixed the settings. |
| Experiment 02 | [Multi-seed results](../results/02_multi_seed_validation/README.md) · [Training runner](../scripts/run_matrix.py) | All 63 jobs were fresh. The earlier baselines lacked comparable timing evidence. |
| Final evaluation software | [Protocol](FINAL_EVALUATION_PROTOCOL.md) · [Testing evidence](../PROGRESS.md) | All 63 checkpoints passed evaluation. See the [official results](../results/03_final_evaluation/README.md). |
| Demo | [Architecture decision](DECISIONS.md) | Local Docker Compose, FastAPI and Next.js selected. Implementation pending. |

The previous Sprint 3 handoff is available in Git history at `3d32f5b:docs/PROJECT_HANDOFF.md`. Its early Colab blockers have been resolved for training.

## How to read the experiment

The split seed is 42. The 3,023 images comprise 1,823 training, 299 validation, 299 probe and 602 test images. The [baseline explanation](explain/sprint-2.md) covers the label mapping. The [evaluation explanation](explain/sprint-4.md) covers the additional metrics.

The pilot fixed the learning rate at 0.01. Fine-tuning uses five epochs on retained images. Random Labeling and SalUn use three epochs with the same fixed wrong labels and retained images. SalUn computes its 50% mask using correct target labels before applying those updates. No mask-density sweep is planned for the primary study.

Each of seeds 0, 1 and 2 has one Original. For each of P25, P21, P24, P05 and P58, the team trained one Retrain and three independent updates from that Original. This gives 21 checkpoints per seed. Evaluating Original for all five targets gives 25 measurement rows per seed. Count its training cost once.

| Method | Retained Macro-F1 | Target recognition | Rejection | Mean compute per run |
|---|---:|---:|---:|---:|
| Original | 88.62% | 85.88% | 10.31% | 36.24 s |
| Retrain | 89.24% | 0.00% | 50.94% | 34.76 s |
| Fine-tuning | 90.95% | 6.63% | 65.65% | 11.12 s |
| Random Labeling | 85.47% | 1.11% | 39.17% | 6.86 s |
| SalUn | 87.90% | 1.11% | 47.10% | 7.22 s |

**Validation only.** These rounded values come from the [across-seed CSV](../results/02_multi_seed_validation/validation_across_seeds_summary.csv). Each seed contributes the mean for five targets. See the CSV for sample deviations. Fine-tuning retained the highest Macro-F1. SalUn and Random Labeling had the same target rate, with higher retention for SalUn. Retrain cannot predict the removed class. The separate test report includes feature recoverability and membership signals.

## What the 57 passing tests establish

The CPU suites exercised mathematical definitions, partition isolation, resume behavior, report generation and deliberately invalid records. The integration fixture recorded 63 distinct synthetic test extractions and zero repeated calls after recovery. It never measured a real model on the held-out images. The chart tests use artificial data and must stay out of the research results.

## Closed evaluation campaign

The [official exports](../results/03_final_evaluation/README.md) are the source for the demo. Evaluation used the tagged revision and a physical copy of the verified image directory in Colab. See the [runbook](FINAL_EVALUATION_RUNBOOK.md). No further test pass is needed.

## What travels with the repository

The checkout includes source, templates, tests, frozen settings, aggregate validation tables and graphs. It excludes images, identity mappings, checkpoints, caches, personal Drive locations, executed notebooks and private coordination files. An authorized operator needs the prepared LFW archive and three training seed directories with their manifests and checkpoint files. All 63 checkpoint hashes were verified in Phase 2. Recheck them at staging. The public checkout alone supports the [synthetic checks](../README.md#local-verification).

## Delivery after evaluation

The demo can be developed independently of the frozen checkout. Complete the demo and its offline fallback, research report, limitations, slides, clean-clone rehearsal and discussion preparation. The [delivery checklist](../SPRINTS.md) tracks these separately from scientific evaluation.
