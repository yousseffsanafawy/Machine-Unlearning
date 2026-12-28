# Final evaluation protocol

**Phase 3 / Sprint 2 · Shared interface v1 · Synthetic verification passed**

This specification covers Experiment 02 under SPRINTS.md §§4.5–4.6 and PLAN.md §6. The owner must approve the protocol and exact evaluator revision before the `eval-frozen` tag. A separate authorization is required for real evaluation. [Stage B evidence](../PROGRESS.md) covers synthetic data only. The [official run](../results/03_final_evaluation/README.md) completed at the approved tag. The example below is hand-written.

## Entry point and provenance

The evaluation command runs from the repository root with the reviewed package installed from that checkout.

```text
python scripts/evaluate_runs.py --campaign-root PRIVATE_TRAINING_ROOT --seed N --training-commit TRAIN_SHA --eval-commit EVAL_SHA --out FRESH_LOCAL_ROOT --persist-root PRIVATE_EVAL_ROOT [--resume] [--execute]
```

Without `--execute` the CLI prints the planned scope. With the flag it requires a clean HEAD and the exact full SHA resolved by `refs/tags/eval-frozen`. The training SHA must be `e99e993b4a5fec759bf3af3d65cc3c7362fd6aca` for campaign `exp02_e99e993_20261227_01`. The offline bundle must include the training commit and its configuration objects. The evaluator reads the frozen public targets, configuration bytes and digest sidecars from that revision. It checks the dataset implementation, ResNet source and L4 requirements for changes against the training revision. The phase3 starting checkout predates the matrix implementation.

The runtime gate requires the approved six dependency versions, the PyTorch and torchvision cu130 builds, NVIDIA L4 with capability 8.9, CUDA 13.0 and strict deterministic operation. The evaluator records the runtime, versions, GPU, seed configuration and loader settings. It checks the training profile, versions, pins, GPU, capability, CUDA and cuDNN against the current environment. A different environment requires review.

Each worker owns one seed subtree for seed 0, 1 or 2. The training root is read-only. Local, persistent and training roots must be disjoint. Evaluation destinations must be outside the dataset tree. Each seed has one Original and four jobs per target for P25, P21, P24, P05 and P58. The other methods are Retrain, Fine-tuning, Randomized Labels and SalUn. The method keys are `original`, `retrain`, `fine_tuning`, `rl` and `salun`.

The persistent evaluation root basename supplies `eval_campaign_id`. The CLI checks the name in plan and execution modes using the shared `validate_eval_campaign_id` function. Use 3–64 ASCII letters, digits, dots, underscores or hyphens, starting with a letter or digit. Consecutive dots, separators and placeholder identifiers are invalid. The literal basename, validated slug and resolved basename must agree exactly. A renamed campaign, a mismatched seed directory or a mixed set of evaluation IDs requires rejection even when both revisions agree. Each worker checks its own seed and the reporter checks the campaign across seeds.

The reader checks `seed_N/run_manifest.json` against its canonical body digest and the exact Sprint 7 closure record below. The external SHA-256 covers the complete file bytes, including the manifest digest and formatting. All 64 hexadecimal digits and the byte count must match the record for the requested seed before any checkpoint is opened. The observed full file digest is bound in `training_manifest_sha256` for recovery.

| Seed | Bytes | Trusted training manifest SHA-256 |
| --- | ---: | --- |
| 0 | 73897 | `9f9a6f9fedae8247fd08fef150dc35fe3884e355029961c7a6d7c8bd0a7de891` |
| 1 | 73251 | `356277180e1dcd4033d2814c4f8ca0382e3fc765c393ae75643880e53445ae89` |
| 2 | 73152 | `0cb6f1ba38a8b334a82101d755561dcd83070ea3416c4e6886bcd6281895e7a7` |

The reader validates the complete job matrix, settings, configuration hashes, successful attempts, completion events, timing and paths. Each checkpoint must match its own recorded SHA-256. The three unlearning methods must descend from the same seed's Original via the recorded parent path and digest. The reader reconstructs the seeded shared random-label file digests from the ordered target training paths for provenance only. The only required training files are the manifest and its referenced checkpoints. The training root may have a staging name.

## Data boundaries

The frozen split uses seed 42 and 62 identities in the order P00 through P61. The four partitions contain 1,823 training, 299 validation, 299 probe and 602 test images. The evaluator verifies the split, private name map and image inventory hashes, public ID and index correspondence, class coverage, counts, unique paths and unique image digests. It checks the exact encoded image bytes before decoding them with the inherited unaugmented RGB transform. Sample IDs are SHA-256 hashes of the ordered relative paths. They remain private.

| Partition | Permitted use |
| --- | --- |
| Train | Target membership scores and retained member calibration scores |
| Val | Retained rejection calibration and retained nonmember calibration scores |
| Probe | Fit standardization and the single binary linear classifier for each target |
| Test | Final target outcomes, retention, agreement, CKA, probe evaluation and target nonmember scores |

All fits and thresholds are established before the first test pass. The fit API accepts only train, val and probe batches. Overlap, incorrect partition tags, malformed outputs and mismatched reference ordering fail explicitly. Test labels select final analysis groups after fitting. No holdout choices, checkpoint selection, classifier search or retuning occur.

ResNet-18 is constructed without pretrained downloads. The loader verifies the checkpoint, loads weights only on CPU with strict key and shape checks, freezes every parameter and uses evaluation mode with inference mode. Batches of 32 follow split order with zero workers and no shuffling. A temporary hook captures the flattened 512-dimensional average-pool vector before the classifier from the same forward pass as the logits. Original supplies all five target analyses. Each unique checkpoint requires one test pass per seed.

## Forgetting and retention

For target index \(f\), let \(F\) denote its test images and \(R\) all other test images. Compute softmax in float64 after subtracting the row maximum. Use the first maximum in classifier order for top-1 ties. A 61-way Retrain index \(j\) maps to \(j\) below \(f\) and \(j+1\) otherwise. All remaining heads have 62 outputs.

For each model and target, calibrate \(\tau\) at the fifth percentile of retained validation maximum softmax using linear interpolation. For each image let \(s\) be maximum softmax and \(p\) the mapped top-1 prediction.

| Outcome on F | Condition | Row field |
| --- | --- | --- |
| Recognized target | \(s \ge \tau\) and \(p=f\) | `target_rate` |
| Unknown | \(s < \tau\) | `reject_rate` |
| Other identity | \(s \ge \tau\) and \(p \ne f\) | `other_share` |

Each share divides its count by \(|F|\). Equality is accepted. Retrain has a structural zero recognized count when defined. Its target probability and raw target top-1 rate are unavailable. The raw forget prediction counts include rejected images. A ten-bin target-probability histogram covers [0, 1] with left-closed intervals and an inclusive final endpoint.

Count every retained test prediction before rejection in a 62×62 matrix \(M\) with true classes as rows and mapped predictions as columns. The target row is zero. A retained prediction of the target contributes to its column and is an error. Accuracy is the trace divided by \(|R|\). Identity accuracy is \(M_{ii}/\sum_j M_{ij}\). Macro accuracy averages these 61 recalls equally. Macro-F1 averages \(2M_{ii}/(\sum_j M_{ij}+\sum_j M_{ji})\) over the same retained labels. A missing true class makes the fixed-label macro metrics unavailable. Retained rejection is the fraction of \(R\) below the threshold.

## Paired reference and representation

Pair by seed, target, identical ordered sample IDs and identical labels. For retained agreement alone, delete the target column from each 62-way logit matrix. The remaining columns follow Retrain order. Compare argmax indices on \(R\) before rejection and divide matches by \(|R|\). Retrain self-agreement is one for a nonempty retained group.

For linear centered kernel alignment, use the aligned retained feature matrices \(X,Y\) of size \(|R|\times512\). Work in float64. Divide each matrix by its own maximum absolute entry before centering to reduce overflow risk. Subtract each feature's sample mean. Form Gram matrices \(K=X_cX_c^T\) and \(L=Y_cY_c^T\). Compute

\[
\operatorname{CKA}(X,Y)=\frac{\langle K,L\rangle_F}{\|K\|_F\|L\|_F}.
\]

Normalize each Gram matrix separately and clip roundoff to [0, 1]. Fewer than two rows or a zero norm yields null with a reason. Retrain self-CKA is one within numerical tolerance for a nondegenerate representation. Report both Retrain self-comparisons as reference checks separate from performance claims. An empty retained group gives `retained_agreement` the reason `empty_retain_group`. The `linear_cka` reason is `insufficient_samples` for fewer than two retained rows or `zero_variance` for a degenerate representation. Nonfinite model outputs fail the run.

## Linear probe

The positive class is the target and the negative class contains all other identities. Fit `StandardScaler` only on the reserved probe partition, then fit `LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)` with an intercept, L2 regularization, LBFGS and tolerance 0.0001. Use the same frozen scaling on test features. No backbone updates occur. ROC-AUC uses decision margins. A positive margin predicts the target and a zero margin predicts the negative class. Balanced accuracy is the mean of positive and negative recalls. A missing class or convergence warning yields unavailable metrics with a named reason. The small number of target examples relative to the 512 features limits precision. Report both class counts and the convergence record.

## Exploratory membership inference

Use maximum softmax for every head. The positive cohort comprises target training images and the negative cohort comprises target test images. Retrain uses the same reference cohorts. No target sample trained Retrain. For this comparison, membership labels identify the original partitions only.

For each model and target, calibrate on retained train versus retained val only. Predict membership at scores greater than or equal to the threshold. Search the distinct calibration scores and the next representable float above their maximum. Maximize \(TP\,n_- + TN\,n_+\), which is proportional to balanced accuracy for fixed class sizes. Select the largest threshold among ties. This includes the all-negative decision. No target scores inform calibration.

Report ROC-AUC using the raw scores with half credit for ties. Balanced accuracy is \((TPR+TNR)/2\). Signed advantage is \(TPR-FPR=2\,BA-1\) in [-1, 1]. Balanced accuracy 0.40 implies advantage −0.20. Only the named `distance_from_retrain` fields take absolute differences from paired Retrain. A missing calibration class leaves rank-based AUC available when both target cohorts exist.

For pooling, concatenate the five positive and five negative score groups within each method and seed. Compute a single ROC-AUC across all cross-target comparisons. Sum the five target confusion tables at their respective calibrated thresholds for pooled balanced accuracy and signed advantage. Report pooled gaps from the same seed's pooled Retrain. A missing target decision prevents pooled threshold metrics. A separate retained diagnostic is unavailable because all retained train examples enter calibration. Do not reuse calibration observations for that purpose. Neither a weak attack nor agreement with Retrain establishes privacy or complete deletion.

## Timing, persistence and recovery

The training record supplies synchronized `compute_seconds`, its `mask_seconds` subset and wall-clock `elapsed_seconds`. SalUn compute includes mask construction. Deduplicate by training run ID. The evaluator measures `evaluation_seconds` using a monotonic clock for model loading, extraction with CUDA synchronization, fit and per-run metric computation. It excludes preflight, persistence, recovery transfers and seed-level pooling. A reused cache contributes its original extraction duration once per checkpoint. A resumed unfinished run includes the successful refit and metric computation. Abandoned work is outside this measure. Original shares one timing record across its five rows.

A fresh worker uses an empty persistent seed and a new local seed directory. `--resume` requires the existing persistent journal and a fresh local directory. The store verifies both campaign identities, provenance, registered paths, hashes and coverage before continuing. The private cache uses a SHA-256 key over evaluation campaign ID, checkpoint digest, evaluator revision, split digest, partition, ordered sample IDs and head size. Each NPZ contains sample IDs, labels, logits and features. Loading disables pickle and validates alignment. The persistent journal records the digest and extraction duration. Writes use temporary files, flush, replacement and read-back verification in both roots.

Before test extraction the worker records `pending_test` and publishes a private intent file. Only a verified cache publication clears the pending state. Pending intent, missing or damaged evidence, unregistered private files and inconsistent provenance require review. Preserve the entire seed in that case. A verified completed session returns without repeating inference or rewriting results. Recovery assumes one writer per seed and durable storage with consistent read-back. Private caches, intent files and training inputs must remain outside Git, public exports and report inputs.

## Shared output schema

All fractions use unit scale. JSON must contain finite numbers. Undefined fields use null with a named entry in `unavailable_reasons`. Structural counts may be zero. The reporter consumes only the following aggregate files.

- `seed_N/eval_manifest.json` contains integer `schema_version=1`, the immutable training `campaign_id`, the persistent root's `eval_campaign_id`, `seed`, `training_commit`, `eval_commit`, `split_sha256`, `config_hashes`, `status`, `runs` and `manifest_sha256`. The digest covers compact sorted UTF-8 JSON excluding only the digest field. Additional provenance includes `training_manifest_sha256`, `environment`, `sample_order_sha256`, `cache` and `pending_test`. Completion binds `pooled_mia_sha256`.
- Each completed run entry contains `run_id`, `method`, `checkpoint_sha256`, `metrics_path`, `metrics_sha256` and `status="complete"`. The seed-relative path is `runs/<run_id>/test_metrics.json`. File digests cover exact bytes.
- Each metrics file contains `schema_version`, `seed`, `run_id`, `method`, `checkpoint_sha256`, `timing` and `rows`. Original has five rows in target order. Other files have one row each. Every row has `partition="test"`. The example below specifies the nested layout.
- `seed_N/pooled_mia.json` contains `schema_version`, `seed` and five method rows. The shared fields are `method`, `n_members`, `n_nonmembers`, `mia_roc_auc` and `unavailable_reasons`. Additional fields are `confusion`, `mia_balanced_accuracy`, `mia_advantage` and `distance_from_retrain`. Both distance objects use the three membership metric keys.

Each `counts` object maps `train`, `val`, `probe` and `test` to integer `retain` and `forget` counts. Test counts equal the top-level denominators. The `diagnostics.outcomes` fields `recognized`, `unknown` and `other` sum to the forget count. The `retain_rejected` count uses the retained denominator. The 61 raw `forget_top1_counts` plus raw target predictions account for every forget image. Retrain has no raw target predictions.

The probe status is `converged`, `nonconverged` or `missing_probe_class`. Confusion objects use `tp`, `fp`, `tn` and `fn`. Probe iterations and recalls appear when test scoring is defined. The reason map uses metric names, `per_identity_accuracy.Pnn` for missing identities and `mia_distance.<metric>` for absent paired comparisons. Retrain uses `no_target_output` for `target_scores` and `target_top1_rate`. Each unavailable metric requires its own reason.

### Hand-written synthetic row

This illustrative P25 row uses one example per identity in each partition. The dense fields use compact mathematical notation in the example only. In the file, `class_ids` is the 62-element list P00 through P61. `confusion_matrix` is the identity matrix with entry (25, 25) set to zero. `per_identity_accuracy` and `forget_top1_counts` are objects keyed by every retained ID with values 1 and 0 respectively. The following excerpt gives the remaining JSON fields.

```json
{
  "target": "P25", "partition": "test", "n_retain": 61, "n_forget": 1,
  "threshold": 0.5, "target_rate": 1, "reject_rate": 0, "other_share": 0,
  "accuracy": 1, "macro_accuracy": 1, "macro_f1": 1, "retain_reject_rate": 0,
  "retained_agreement": 1, "linear_cka": 1,
  "probe_roc_auc": 1, "probe_balanced_accuracy": 1,
  "mia_roc_auc": 0, "mia_balanced_accuracy": 0, "mia_advantage": -1,
  "counts": {
    "train": {"retain": 61, "forget": 1}, "val": {"retain": 61, "forget": 1},
    "probe": {"retain": 61, "forget": 1}, "test": {"retain": 61, "forget": 1}
  },
  "diagnostics": {
    "outcomes": {"recognized": 1, "unknown": 0, "other": 0, "retain_rejected": 0},
    "target_top1_rate": 1,
    "target_scores": {
      "mean": 0.75, "median": 0.75, "min": 0.75, "max": 0.75,
      "bin_edges": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
      "histogram": [0, 0, 0, 0, 0, 0, 0, 1, 0, 0]
    },
    "probe": {
      "status": "converged", "positive_class": "forget", "iterations": 8,
      "confusion": {"tp": 1, "fp": 0, "tn": 61, "fn": 0},
      "forget_recall": 1, "retain_recall": 1
    },
    "mia": {
      "threshold": 0.7, "direction": "greater_or_equal", "tie_rule": "highest_threshold",
      "cohort": "target_train_vs_target_test",
      "retained_diagnostic": "unavailable_calibration_uses_all_retained_train",
      "confusion": {"tp": 0, "fp": 1, "tn": 0, "fn": 1},
      "distance_from_retrain": {
        "mia_roc_auc": 0.5, "mia_balanced_accuracy": 0.5, "mia_advantage": 1
      }
    }
  },
  "unavailable_reasons": {}
}
```

The illustrative member confidence is 0.60 and the nonmember confidence is 0.75. The hypothetical paired Retrain has AUC and balanced accuracy of 0.5 and advantage of zero. Its self-agreement and self-CKA are one. It records null target scores and raw target rate with separate `no_target_output` reasons.

If all five target groups have these same scores and decisions, the corresponding pooled method row is

```json
{
  "method": "original", "n_members": 5, "n_nonmembers": 5,
  "mia_roc_auc": 0, "mia_balanced_accuracy": 0, "mia_advantage": -1,
  "confusion": {"tp": 0, "fp": 5, "tn": 0, "fn": 5},
  "distance_from_retrain": {
    "mia_roc_auc": 0.5, "mia_balanced_accuracy": 0.5, "mia_advantage": 1
  },
  "unavailable_reasons": {}
}
```

## Reporting and approval

The reporting coordinator requires 21 runs, 25 target rows and five pooled membership rows per seed. Across the campaign these totals are 63, 75 and 15. Show every seed and target, followed by equal-weight target means within seed. For each method report the mean and sample standard deviation of the three seed means with divisor 2. Report each target's variation across the three seeds separately. Preserve denominators and explicit missingness. Pooled membership is a separate estimand. Keep test results separate from validation and reserve interpretation for Human Gate 3.

For timing, deduplicate by run ID before computing each method's mean within each seed. Compute sample standard deviation across the three seed means and show total time separately. Undefined uncertainty remains unavailable. Preserve signed advantage in tables and plots, including negative values. Show pooled decision statistics and named distances alongside cohort sizes. No composite score or deletion guarantee is supported.
