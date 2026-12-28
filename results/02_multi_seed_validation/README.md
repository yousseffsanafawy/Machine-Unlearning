# Experiment 02 · Multi-target, multi-seed unlearning matrix

> Validation only. The five deletion requests share an Original within each seed and have overlapping retained cohorts. Treat them as paired comparisons. See the [official evaluation](../03_final_evaluation/README.md) for test results.

**Validation only · 5 targets (`P25`, `P21`, `P24`, `P05`, `P58`) · 3 seeds (`0`, `1`, `2`) · 63 unique jobs · 75 validation rows**

How closely do the frozen unlearning updates reproduce Retrain across five independent
forgetting targets and three training seeds, while preserving retained-identity performance
and reducing compute cost? All values below come from the validation split only. No probe
or test images were accessed.

## Protocol & sample counts

- **Targets and validation counts (`299` total validation images):**
  `P25` (`n_retain=293`, `n_forget=6`), `P21` (`292`, `7`), `P24` (`294`, `5`),
  `P05` (`291`, `8`), and `P58` (`285`, `14`).
- **Frozen training settings ([Human Gate 2](../../configs/unlearning/README.md)):**
  learning rate `0.01`, Fine-tuning `5` epochs, Random Labeling `3` epochs,
  SalUn `3` epochs with global `50%` gradient mask (`mask_density=0.5`).
  Each unlearning job starts independently from its seed's verified Original checkpoint.
  Random Labeling and SalUn share the same fixed wrong labels within each `(target, seed)`.
- **Job accounting & baseline provenance:** `63` unique logical jobs (`3` Original,
  `15` Retrain, `15` Fine-tuning, `15` Random Labeling, `15` SalUn), all freshly trained
  (`0` reused baselines under Option B because historical pilot checkpoints lacked comparable
  matrix timing evidence). Original is evaluated against all five targets per seed (`15` rows)
  but counted once per seed (`3` unique `run_id`s) for total compute and elapsed time.

## Across-seeds validation summary

Each method's per-seed average across the five targets is treated as one independent unit
(`n_seeds = 3`), summarized below as mean ± sample standard deviation (`ddof = 1`).
See [all 75 target-seed rows](validation_by_target_seed.csv),
[25 per-target summaries](validation_by_target_summary.csv),
[5 across-seed method summaries](validation_across_seeds_summary.csv), and
[deduplicated timing provenance](timing_provenance_summary.csv).

| Method | Unique jobs (reused/fresh) | Retained macro-F1 | Target rate | Reject rate | Other identity | Target-val agreement | Sync compute / run (s) | Mask / run (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 3 (0/3) | 88.62% ± 2.21% | 85.88% ± 4.19% | 10.31% ± 3.24% | 3.81% ± 1.25% | 2.74% ± 1.44% | 36.24 ± 0.34 | 0.000 |
| Retrain | 15 (0/15) | 89.24% ± 0.97% | 0.00% ± 0.00% | 50.94% ± 2.82% | 49.06% ± 2.82% | — | 34.76 ± 0.27 | 0.000 |
| Fine-tuning | 15 (0/15) | 90.95% ± 0.28% | 6.63% ± 4.53% | 65.65% ± 8.68% | 27.72% ± 8.40% | 34.11% ± 4.90% | 11.12 ± 0.12 | 0.000 |
| Random Labeling | 15 (0/15) | 85.47% ± 1.09% | 1.11% ± 1.92% | 39.17% ± 11.17% | 59.72% ± 12.76% | 33.21% ± 7.92% | 6.86 ± 0.03 | 0.000 |
| SalUn (50%) | 15 (0/15) | 87.90% ± 0.83% | 1.11% ± 1.92% | 47.10% ± 9.02% | 51.79% ± 7.23% | 38.51% ± 5.69% | 7.22 ± 0.03 | 0.075 ± 0.028 |

- **Timing totals (63 unique `run_id`s on NVIDIA L4, `mixed_hardware = False`):**
  synchronized compute totals `1008.32 s` (including `1.12 s` across all 15 SalUn masks);
  total job elapsed time (production through durable persistence, before matrix validation)
  totals `3670.37 s`.

## Validation comparisons

![Forgetting and retention by target and seed](graphs/by_target_seed_forgetting_retention.png)

![Across-seeds validation means and sample standard deviations](graphs/across_seeds_metrics_mean_std.png)

<details>
<summary>Rejection, other-identity share, agreement and timing provenance</summary>

![Rejection, other-identity share and target-validation agreement by target and seed](graphs/by_target_seed_rejection_other_agreement.png)

![Timing provenance across unique run IDs](graphs/timing_provenance_comparison.png)

</details>

## Limitations & scope boundaries

- **Validation only:** These results do not establish final test performance or complete
  identity deletion. Phase 3 (`eval-frozen`) is required before any probe or test access.
- **Pilot overlap:** `P25` seed 0 validation images also informed hyperparameter selection
  in [Experiment 01](../01_p25_seed0_validation/README.md).
- **Agreement scope:** The `agreement` column here compares **target-validation (`F`)**
  predictions against Retrain in the common label space (Retrain's own cell is empty).
  Phase 3 will evaluate **retained-class (`R`) agreement** separately.
- **Target recognition detail:** Both Random Labeling and SalUn recognized `1/6` target
  validation images on `P25` seed 0 (`16.67%` for that single `(target, seed)` cell, which
  averages to `1.11%` across all 5 targets and 3 seeds).

## Reproduction & sanitization

- [Matrix notebook](../../notebooks/experiment_02_colab.ipynb) and [runner](../../scripts/run_matrix.py)
- Training revision `e99e993b4a5fec759bf3af3d65cc3c7362fd6aca` on NVIDIA L4 (`requirements-colab-l4.txt`)
- [Repaired split checksum](../../data/splits/splits.json.sha256)
- **Sanitization:** The four CSVs and four PNGs are verbatim exports from the verified
  complete coordinator report (`coordinator_reports/complete/`), audited to contain zero
  person names, private paths, Drive links, or credentials (zero numeric edits). Raw logs,
  seed manifests, coordinator JSON, executed notebooks, and model checkpoints remain private.
