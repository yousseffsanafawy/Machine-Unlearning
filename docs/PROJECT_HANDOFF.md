# Forget Me | Team handoff for Youssef

**Phase 3, Sprint 2 · Synthetic verification passed · Official evaluation pending**

The team has trained all 63 models needed for this study. The next experiment measures their behavior on held-out images. Do not repeat tuning or training. The validation snapshots below and the evaluator tests address different questions.

## What we completed

| Work | Evidence | Decision |
|---|---|---|
| Dataset audit and duplicate repair | [Audit](DATA_AUDIT.md) · [Split protocol](DATA_PROTOCOL.md) | 62 identities, 3,023 images, five fixed deletion targets |
| Original and Retrain baselines | [Pilot report](gpu_pilot_report.md) · [Model settings](../configs/model/resnet18.yaml) | Compare each method to a target-excluded reference from the same seed |
| Experiment 01 | [P25, seed 0](../results/01_p25_seed0_validation/README.md) | Nine tuning trials produced 36 validation candidates. Gate 2 fixed the settings. |
| Experiment 02 | [Multi-seed results](../results/02_multi_seed_validation/README.md) · [Training runner](../scripts/run_matrix.py) | All 63 jobs were fresh. The earlier baselines lacked comparable timing evidence. |
| Final evaluation software | [Protocol](FINAL_EVALUATION_PROTOCOL.md) · [Testing evidence](../PROGRESS.md) | Synthetic checks passed. No official test results exist at this handoff. |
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

**Validation only.** These rounded values come from the [across-seed CSV](../results/02_multi_seed_validation/validation_across_seeds_summary.csv). Each seed contributes the mean for five targets. See the CSV for sample deviations. Fine-tuning retained the highest Macro-F1. SalUn and Random Labeling had the same target rate, with higher retention for SalUn. Retrain cannot predict the removed class. The held-out evaluation must still examine feature recoverability and membership signals.

## What the 57 passing tests establish

The CPU suites exercised mathematical definitions, partition isolation, resume behavior, report generation and deliberately invalid records. The integration fixture recorded 63 distinct synthetic test extractions and zero repeated calls after recovery. It never measured a real model on the held-out images. The chart tests use artificial data and must stay out of the research results.

## Next operation on Colab

1. Review the exact clean evaluator commit and freeze it with `eval-frozen`. Obtain explicit authorization before opening protected inputs. The immutable training commit is `e99e993b4a5fec759bf3af3d65cc3c7362fd6aca`.
2. Follow the [runbook](FINAL_EVALUATION_RUNBOOK.md) with the [evaluation notebook](../notebooks/final_evaluation_colab.ipynb) and its matching offline Git bundle. Use the prepared split and private training campaign. Verify the L4 environment and staged digests.
3. For each checkpoint, fit calibration from the specified training and validation cohorts and a fixed binary probe on the 299 probe images. Evaluate the 602 test images once per checkpoint. Original reuses one pass across targets. This is 37,926 test image predictions on 602 distinct images.
4. Verify seed 0 before proceeding to seeds 1 and 2. Preserve interrupted evidence and stop on ambiguous test intent. Rebuild reports from the saved metrics without repeating inference.
5. Require 63 unique jobs, 75 target rows, 15 pooled membership rows, verified artifact hashes and a clean privacy audit. Review results at Human Gate 3 before interpretation. Report limitations without retuning.

## What travels with the repository

The checkout includes source, templates, tests, frozen settings, aggregate validation tables and graphs. It excludes images, identity mappings, checkpoints, caches, personal Drive locations, executed notebooks and private coordination files. An authorized operator needs the prepared LFW archive and three training seed directories with their manifests and checkpoint files. All 63 checkpoint hashes were verified in Phase 2. Recheck them at staging. The public checkout alone supports the [synthetic checks](../README.md#local-verification).

## Delivery after evaluation

The demo can be developed independently of the frozen checkout. Complete the demo and its offline fallback, research report, limitations, slides, clean-clone rehearsal and discussion preparation. The [delivery checklist](../SPRINTS.md) tracks these separately from scientific evaluation.
