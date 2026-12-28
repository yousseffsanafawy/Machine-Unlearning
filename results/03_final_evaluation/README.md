# Official held-out evaluation

[Results](results.csv) · [Across-seed summary](across_seeds_summary.csv) · [Membership inference](pooled_mia_summary.csv) · [Seven figures](graphs/) · [Integrity record](report_manifest.json)

The frozen evaluator `870e287` (tag `eval-frozen`) evaluated checkpoints trained at `e99e993`. Campaign `phase3_eval_870e287_01` completed on NVIDIA L4. All 63 jobs, 75 target comparisons and 15 pooled membership records passed the report audit. No seeds were excluded. The 24 generated files match the manifest. The README is separate from these exports.

Each seed uses 602 test images. Five targets share one Original per seed. A single test extraction per checkpoint gives 37,926 predictions over the same 602 distinct images. Each method's mean gives equal weight to targets within a seed and then to each of three seeds. The CSV reports sample standard deviations across seeds.

| Method | Retained Macro-F1 | Target recognition | Probe balanced accuracy | Membership ROC-AUC¹ |
|---|---:|---:|---:|---:|
| Original | 91.19% | 89.73% | 94.17% | 0.785 |
| Retrain | 91.25% | 0.00% | 76.17% | 0.544 |
| Fine-tuning | 92.55% | 5.13% | 94.05% | 0.536 |
| Random Labeling | 87.25% | 0.00% | 91.04% | 0.624 |
| SalUn | 89.83% | 0.00% | 90.33% | 0.608 |

¹ Mean per-target area under the receiver operating characteristic curve for the exploratory membership attack. Pooled measurements are reported separately.

SalUn and Random Labeling produced no accepted target predictions. Their features still supported strong linear classification of the target. Retrain cannot emit the deleted class, so its target score and raw target top-1 rate are unavailable. Small target groups, overlapping cohorts and the specific attack limit the conclusions. These results do not establish complete identity erasure.

Use the [metric definitions](../../docs/FINAL_EVALUATION_PROTOCOL.md) for interpretation. The test set is closed. Reuse the saved reports for the demo and discussion. Raw images, private caches, per-image outputs and weights are excluded.
