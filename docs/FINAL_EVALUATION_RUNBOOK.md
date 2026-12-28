# Phase 3 Final Evaluation Execution Runbook

**Staging note.** The Linux staging helper created a symbolic link at `data/raw/lfw_home/lfw_funneled`. The evaluator rejects links inside the raw root. Before inference, the operator verified the archive, preserved the link in scratch and copied the verified directory to the expected local path. The frozen code and path checks remained intact. The template alone does not include this operational correction.

**Campaign closed.** Use the [published results](../results/03_final_evaluation/README.md). Keep the original test campaign read-only. See [evidence](../PROGRESS.md) and the [metric definitions](FINAL_EVALUATION_PROTOCOL.md). The default is one L4. Stage training inputs once in runtime storage and use Drive for durable recovery. Record the approved evaluator revision and preserve the existing training revision.

This runbook records the procedure for the authorized execution of **Phase 3 Final Evaluation**
on the 63 checkpoints produced in Phase 2 (`exp02_e99e993_20261227_01`).
No test or probe partition access is permitted until all pre-freeze gates below pass.

---

## 1. Pre-Freeze Prerequisites (Before Any Live Evaluation)

1. **Revision & campaign separation:**
   - **Immutable Training Revision (`TRAINING_COMMIT`):** `e99e993b4a5fec759bf3af3d65cc3c7362fd6aca`,
     training `campaign_id = exp02_e99e993_20261227_01`.
   - **Frozen Evaluator Revision (`EVAL_COMMIT`):** the reviewed, clean Phase 3 commit
     tagged **`eval-frozen`** by the project owner after Sprint 2 synthetic verification
     passes Architect review.
   - **Evaluation Campaign Identity (`eval_campaign_id`):** bound from the validated
     persistent evaluation root directory name (`EVAL_CAMPAIGN_ID`, slug `3–64` chars
     matching `^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$`). Mixed `eval_campaign_id` values
     across seeds are rejected even when source revisions match.
2. **Offline Git bundle (zero GitHub connectivity inside Colab):**
   - Package `EVAL_COMMIT`, the `eval-frozen` tag, **and** the immutable training commit
     `e99e993b4a5fec759bf3af3d65cc3c7362fd6aca` into a single local Git bundle outside the
     checkout (so `scripts/evaluate_runs.py` can read `e99e993`'s tracked frozen configs
     offline via Git) and record its SHA-256 digest.
   - Upload the verified bundle and matching `notebooks/final_evaluation_colab.ipynb`
     to private Google Drive (`MyDrive/forget-me-private/`).
3. **Read-only inputs verified:**
   - LFW split bundle (`forget_me_lfw_split_bundle_20261225.tar.gz`, SHA-256 `ca2f0c1f...`).
   - Verified Phase 2 training campaign (`exp02_e99e993_20261227_01`, 63/63 checkpoints and
     all three full training manifest SHA-256 digests verified in Phase 2 / Sprint 7).

---

## 2. Operating Modes & Protected-Access Gates

All controls live in **Cell 0** before Drive mount or staging:

- **Plan-only mode (`EXECUTE_EVALUATION = False`, `RUN_REPORT_BUILDER = False`):**
  Runs without mounting Drive or touching real datasets/checkpoints; emits planned seed scope.
- **Report-only mode (`EXECUTE_EVALUATION = False`, `RUN_REPORT_BUILDER = True`):**
  Skips dataset and checkpoint staging completely; mounts Drive only to read saved
  `eval_manifest.json`, `test_metrics.json`, and `pooled_mia.json` files and rebuild reports.
- **Gated execution mode (`EXECUTE_EVALUATION = True`, `CONFIRM_EVALUATION_EXECUTION = True`):**
  Rechecks `require_protected_eval_access(...)` live at the point of staging AND before
  launching `scripts/evaluate_runs.py --execute` (verifying double opt-in, clean checkout
  at `EVAL_COMMIT`, `refs/tags/eval-frozen -> EVAL_COMMIT`, and immutable `TRAINING_COMMIT`
  without relying on Python `assert` or stale booleans).

---

## 3. Runtime Assignment & Single-Writer Isolation

- **Seed 0 first:** Start **Seed 0 alone** (`SEEDS_TO_RUN = [0]`) on one NVIDIA L4 runtime.
  Verify `seed_0/eval_manifest.json`, `seed_0/pooled_mia.json`, and all 21
  `seed_0/runs/<run_id>/test_metrics.json` files on Drive before scaling out.
- **Scaling to available L4 GPUs:**
  - **1 GPU:** After verifying seed 0, use `SEEDS_TO_RUN = [1, 2]` sequentially in the same runtime with the same campaign identifier and fresh local output paths.
  - **2 GPUs:** Runtime A `[0]` then `[2]`; Runtime B `[1]` after Seed 0 is verified.
  - **3 GPUs:** Runtime A `[0]`, Runtime B `[1]`, Runtime C `[2]` (after Seed 0 is verified).
- **Isolation rules:**
  - Every cooperating runtime must share the exact same `EVAL_CAMPAIGN_ID`,
    `TRAINING_COMMIT`, and `EVAL_COMMIT`.
  - Each worker writes exclusively to `<PERSIST_EVAL_ROOT>/seed_<N>`. Never run two
    writers against the same `seed_<N>` directory.
  - Always use a fresh local `--out` directory under `/content` on every invocation,
    including `--resume`.

---

## 4. Scientific Metric Conventions & Interruption Recovery

- **Signed Membership Advantage:** `mia_advantage = TPR - FPR = 2 * mia_balanced_accuracy - 1`
  in `[-1, 1]` (negative values preserve below-chance direction and are never clipped).
  Only explicitly named distances from paired Retrain take absolute values. Retrain's target
  cohorts are reference cohorts (no target sample trained Retrain).
- **Retrain Self-Comparisons:** Retrain self-agreement (`1.0`) and self-CKA (`1.0` when
  nondegenerate) are reported as reference checks, separate from unlearning performance claims.
- **Across-Seed Timing Uncertainty:** Deduplicated by unique `run_id` within each seed;
  across-seed mean and sample SD (`ddof=1`) are computed across the three per-seed means.
  Total campaign/seed timings are reported separately in `timing_summary.csv`.
- **Interrupted Seed Recovery:** Add only interrupted seed(s) with valid `eval_manifest.json`
  to `RESUME_SEEDS` with a fresh local `--out`. If `pending_test` is set or an uninitialized
  non-empty directory lacks `eval_manifest.json`, **stop for architecture review** and preserve
  all partial files intact.

---

## 5. Single Coordinator Report Rebuild (Zero Inference)

```bash
python scripts/build_report.py \
  --eval-root <PRIVATE_EVAL_ROOT> \
  --training-commit e99e993b4a5fec759bf3af3d65cc3c7362fd6aca \
  --eval-commit <EVAL_COMMIT> \
  --out <REPORT_ROOT>
```

- Complete campaigns (`63` unique runs, `75` test rows, `15` pooled MIA rows, `0` issues)
  write verified CSVs (`results.csv`, `per_target_summary.csv`, `across_seeds_summary.csv`,
  `reference_differences.csv`, `pooled_mia_per_seed.csv`, `pooled_mia_summary.csv`,
  `timing_summary.csv`, `missingness_summary.csv`, `confusion_summary.csv`,
  `per_identity_accuracy_summary.csv`, `target_score_histograms.csv`,
  `forget_top1_confusion.csv`, aggregated 62×62 `confusion_matrices/`),
  `report_manifest.json`, and 7 publication figures (300 DPI) strictly under
  `<REPORT_ROOT>/complete/` and exit `0`.
- Incomplete or inconsistent campaigns exclude invalid seeds, write strictly under
  `<REPORT_ROOT>/partial_diagnostics/` (never creating `complete/`), and exit `2`.
- **Disconnect only the dedicated evaluation runtimes** once Drive persistence is verified.
