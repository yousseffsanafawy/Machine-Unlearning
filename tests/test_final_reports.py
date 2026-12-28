"""Offline synthetic tests for Phase 3 final evaluation notebook, CLI, and report builder.

All inputs are synthetic fixtures matching Sol 6.2's v1 evaluator schema with
zero real dataset, checkpoint, probe, or test-partition access.
"""

from __future__ import annotations

import ast
import csv
import json
import statistics
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from forget_me.final_reports import (
    EXPECTED_CLASS_IDS,
    EXPECTED_POOLED_MIA_TOTAL,
    EXPECTED_TOTAL_ROWS,
    EXPECTED_TOTAL_RUNS,
    FINAL_METHODS,
    FINAL_SEEDS,
    FINAL_TARGETS,
    IMMUTABLE_TRAINING_CAMPAIGN_ID,
    IMMUTABLE_TRAINING_COMMIT,
    SCHEMA_VERSION,
    audit_final_evaluation,
    audit_public_export_privacy,
    build_eval_runtime_assignment_guide,
    build_evaluate_runs_command,
    build_final_report,
    build_report_command,
    format_final_report_summary,
    load_and_audit_eval_seed,
    plan_and_preflight_eval_seeds,
    require_protected_eval_access,
    stage_verified_training_seed_for_eval,
    validate_eval_campaign_id,
)
from forget_me.utils.hashing import canonical_json_bytes, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
FINAL_NOTEBOOK = REPO_ROOT / "notebooks" / "final_evaluation_colab.ipynb"
TRAIN_SHA = IMMUTABLE_TRAINING_COMMIT
EVAL_SHA = "f" * 40
OTHER_EVAL_SHA = "e" * 40
SPLIT_SHA = "2" * 64
EVAL_CAMPAIGN_ID = "phase3_eval_synth_01"
OTHER_EVAL_CAMPAIGN_ID = "phase3_eval_synth_02"
CFG_HASHES = {
    "targets": "1" * 64,
    "data": "2" * 64,
    "model": "3" * 64,
    "fine_tuning": "4" * 64,
    "rl": "5" * 64,
    "salun": "6" * 64,
}


def _make_confusion(
    n_retain: int, target_idx: int, *, allow_target_pred: bool = True
) -> list[list[int]]:
    """Build a 62x62 confusion matrix with positive support in every retained class."""
    mat = [[0] * 62 for _ in range(62)]
    retained_indices = [i for i in range(62) if i != target_idx]
    base, rem = divmod(n_retain, len(retained_indices))
    for pos, idx in enumerate(retained_indices):
        cnt = base + (1 if pos < rem else 0)
        mat[idx][idx] = cnt
    # Introduce 2 retained misclassifications on the first retained class.
    # For Retrain, never predict the removed target column; for other methods, preserve 1 target
    # prediction as a retained error.
    first_idx = retained_indices[0]
    alt_idx = retained_indices[1]
    alt2_idx = retained_indices[2]
    mat[first_idx][first_idx] -= 2
    mat[first_idx][alt_idx] += 1
    if allow_target_pred:
        mat[first_idx][target_idx] += 1
    else:
        mat[first_idx][alt2_idx] += 1
    return mat


def _macro_f1_from_confusion(cm: list[list[int]], target_idx: int) -> float:
    """Compute retained Macro-F1 over the 61 retained labels via 2*diag/(row_sum + col_sum)."""
    f1_vals: list[float] = []
    for idx in range(62):
        if idx == target_idx:
            continue
        row_sum = sum(cm[idx])
        col_sum = sum(cm[r][idx] for r in range(62))
        denom = row_sum + col_sum
        f1_vals.append((2.0 * cm[idx][idx] / denom) if denom > 0 else 0.0)
    return statistics.fmean(f1_vals)


def _write_synthetic_eval_seed(
    eval_root: Path,
    *,
    seed: int,
    training_commit: str = TRAIN_SHA,
    eval_commit: str = EVAL_SHA,
    campaign_id: str = IMMUTABLE_TRAINING_CAMPAIGN_ID,
    eval_campaign_id: str = EVAL_CAMPAIGN_ID,
    split_sha256: str = SPLIT_SHA,
    status: str = "complete",
    negative_advantage_method: str | None = None,
    bad_advantage_identity: bool = False,
    unrelated_reason_for_null: bool = False,
    null_probe_with_reason: bool = False,
    bad_share_sum: bool = False,
    out_of_range_metric: bool = False,
    bad_class_ids_order: bool = False,
    bad_retained_id_keys: bool = False,
    nonzero_target_confusion_row: bool = False,
    bad_pooled_counts: bool = False,
    omit_pooled_sha: bool = False,
    tamper_pooled: bool = False,
    tamper_one_metrics: bool = False,
    inject_nan: bool = False,
    corrupt_manifest: bool = False,
    vary_target_compute: bool = False,
    omit_pooled_key: str | None = None,
    bad_pooled_confusion_counts: bool = False,
    bad_pooled_confusion_ba: bool = False,
    bad_pooled_distance: bool = False,
    extra_run_id_suffix: bool = False,
    zero_attempt_run_id: bool = False,
    non_canonical_metrics_path: bool = False,
    omit_diag_key: str | None = None,
    bad_outcome_vs_rate: bool = False,
    bad_per_id_vs_cm: bool = False,
    retrain_nonzero_target_rate: bool = False,
    retrain_bad_self_agreement: bool = False,
    bad_forget_top1_sum: bool = False,
    bad_target_scores_hist: bool = False,
    bad_macro_f1_vs_cm: bool = False,
    retrain_nonzero_target_col: bool = False,
    shift_p25_test_forget: int = 0,
) -> Path:
    seed_dir = eval_root / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    runs_entries: list[dict[str, object]] = []
    run_specs: list[tuple[str, str, list[str]]] = [
        (f"original_s{seed}_a0001", "original", list(FINAL_TARGETS))
    ]
    for target in FINAL_TARGETS:
        for method in ("retrain", "fine_tuning", "rl", "salun"):
            is_rl_p25 = method == "rl" and target == "P25"
            attempt = "a0000" if (zero_attempt_run_id and is_rl_p25) else "a0001"
            suffix = "_extra" if (extra_run_id_suffix and is_rl_p25) else ""
            run_specs.append((f"{method}_{target}_s{seed}_{attempt}{suffix}", method, [target]))

    # Track per-method target cohort totals for pooled_mia.json consistency.
    train_forget_by_target = {t: 30 + idx for idx, t in enumerate(FINAL_TARGETS)}
    test_forget_by_target = {
        t: (10 + idx + (shift_p25_test_forget if t == "P25" else 0))
        for idx, t in enumerate(FINAL_TARGETS)
    }

    # Precompute exact per-(target, method) MIA values so paired Retrain distances reconcile.
    mia_specs: dict[tuple[str, str], dict[str, float | int]] = {}
    for target in FINAL_TARGETS:
        n_mem = train_forget_by_target[target]
        n_nonmem = test_forget_by_target[target]
        for m_idx, method in enumerate(FINAL_METHODS):
            if method == negative_advantage_method:
                # Choose tp, tn so 0.5*(tp/n_mem + tn/n_nonmem) < 0.50 (negative advantage).
                tp = round(0.40 * n_mem)
                tn = round(0.40 * n_nonmem)
            else:
                tp = min(n_mem - 1, max(1, round((0.55 + 0.03 * (4 - m_idx)) * n_mem)))
                tn = min(n_nonmem - 1, max(1, round((0.52 + 0.02 * (4 - m_idx)) * n_nonmem)))
            fp = n_nonmem - tn
            fn = n_mem - tp
            m_ba = 0.5 * (tp / n_mem + tn / n_nonmem)
            m_adv = 2.0 * m_ba - 1.0
            m_auc = 0.50 + 0.04 * (4 - m_idx) + 0.005 * seed
            mia_specs[(target, method)] = {
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "mia_roc_auc": m_auc,
                "mia_balanced_accuracy": m_ba,
                "mia_advantage": m_adv,
            }

    for r_idx, (run_id, method, targets) in enumerate(run_specs):
        ckpt_sha = f"{(seed * 31 + r_idx + 1) % 16:x}" * 64
        m_idx = FINAL_METHODS.index(method)
        t_offset = (
            FINAL_TARGETS.index(targets[0])
            if (vary_target_compute and len(targets) == 1)
            else 0
        )
        # Same per-seed mean across seeds even when targets vary wildly within each seed!
        compute_s = (
            36.0 + 0.5 * seed
            if method in ("original", "retrain")
            else 10.0 + m_idx + (2.0 * (t_offset - 2) if vary_target_compute else 0.0)
        )
        mask_s = 0.08 if method == "salun" else 0.0
        elapsed_s = compute_s + 20.0
        eval_s = 4.5 + 0.1 * m_idx

        rows_payload: list[dict[str, object]] = []
        for target in targets:
            n_forget = test_forget_by_target[target]
            n_retain = 602 - n_forget
            t_class = int(target[1:])
            unavailable: dict[str, str] = {}

            probe_auc: float | None = 0.52 + 0.05 * (4 - m_idx) + 0.01 * seed
            if method == "salun" and target == "P25" and null_probe_with_reason:
                probe_auc = None
                unavailable["probe_roc_auc"] = "single_class_in_synthetic_fixture"
            elif method == "salun" and target == "P25" and unrelated_reason_for_null:
                probe_auc = None
                unavailable["unrelated_field"] = "should_not_excuse_probe_roc_auc"
            elif method == "salun" and target == "P25" and inject_nan:
                probe_auc = float("nan")
            elif method == "salun" and target == "P25" and out_of_range_metric:
                probe_auc = 1.25

            # Sol v1: Retrain self-agreement == 1.0 and self-CKA == 1.0 when nondegenerate.
            if method == "retrain":
                bad_self = retrain_bad_self_agreement and target == "P25"
                retained_agreement = 0.92 if bad_self else 1.0
                linear_cka = 1.0
            else:
                retained_agreement = 0.80 + 0.02 * m_idx + 0.01 * seed
                linear_cka = 0.82 + 0.03 * m_idx

            ms = mia_specs[(target, method)]
            ret_ms = mia_specs[(target, "retrain")]
            mia_bal = float(ms["mia_balanced_accuracy"])
            mia_adv = float(ms["mia_advantage"])
            if method == "rl" and target == "P25" and bad_advantage_identity:
                mia_adv = abs(mia_adv) + 0.15  # violates signed identity
            mia_auc = float(ms["mia_roc_auc"])

            # Exact integer outcome counts reconciled to unrounded rates.
            if method == "original":
                rec_cnt = max(1, n_forget - 2)
                unk_cnt = 1
            elif method == "retrain":
                rec_cnt = 1 if (retrain_nonzero_target_rate and target == "P25") else 0
                unk_cnt = n_forget // 2
            else:
                rec_cnt = 1
                unk_cnt = min(n_forget - rec_cnt, (n_forget // 2) + (m_idx % 2))
            oth_cnt = n_forget - rec_cnt - unk_cnt

            target_rate = rec_cnt / n_forget
            reject_rate = unk_cnt / n_forget
            other_share = oth_cnt / n_forget
            if method == "fine_tuning" and target == "P25" and bad_share_sum:
                other_share = other_share + 0.10
            if method == "fine_tuning" and target == "P25" and bad_outcome_vs_rate:
                # Shares still sum to 1.0, but disagree with outcomes.{recognized,other}.
                target_rate = (rec_cnt + 1) / n_forget
                other_share = (oth_cnt - 1) / n_forget

            retain_rej_cnt = 12
            retain_reject_rate = retain_rej_cnt / n_retain

            allow_t_pred = (method != "retrain") or (
                retrain_nonzero_target_col and target == "P25"
            )
            cm = _make_confusion(n_retain, t_class, allow_target_pred=allow_t_pred)
            if method == "rl" and target == "P25" and nonzero_target_confusion_row:
                cm[t_class][t_class] = 1
            accuracy = (n_retain - 2) / n_retain
            macro_f1 = _macro_f1_from_confusion(cm, t_class)
            if method == "rl" and target == "P25" and bad_macro_f1_vs_cm:
                macro_f1 = max(0.0, macro_f1 - 0.15)

            class_ids = (
                list(reversed(EXPECTED_CLASS_IDS))
                if (bad_class_ids_order and method == "rl")
                else list(EXPECTED_CLASS_IDS)
            )
            retained_ids = [cid for cid in EXPECTED_CLASS_IDS if cid != target]
            per_id_acc = {
                cid: cm[c_idx][c_idx] / sum(cm[c_idx])
                for c_idx, cid in enumerate(EXPECTED_CLASS_IDS)
                if cid != target
            }
            macro_accuracy = statistics.fmean(per_id_acc.values())
            if bad_per_id_vs_cm and method == "rl" and target == "P25":
                per_id_acc[retained_ids[0]] = 0.123456
            if bad_retained_id_keys and method == "rl" and target == "P25":
                per_id_acc[target] = 0.50  # forbidden target key in 61-key retained dict

            # Raw top-1 counts (distinct from accepted outcomes: raw top-1 can exceed rec_cnt).
            forget_top1_counts = {cid: 0 for cid in retained_ids}
            if method == "retrain":
                unavailable["target_top1_rate"] = "no_target_output"
                unavailable["target_scores"] = "no_target_output"
                t_top1 = None
                t_scores = None
                forget_top1_counts[retained_ids[0]] = n_forget
            else:
                raw_t_cnt = min(n_forget, rec_cnt + (1 if method != "original" else 0))
                t_top1 = raw_t_cnt / n_forget
                forget_top1_counts[retained_ids[0]] = n_forget - raw_t_cnt
                hist = [n_forget - 1, 1] + [0] * 8
                if bad_target_scores_hist and method == "rl" and target == "P25":
                    hist[0] += 2
                t_scores = {
                    "mean": 0.40,
                    "median": 0.38,
                    "min": 0.05,
                    "max": 0.92,
                    "bin_edges": [i / 10 for i in range(11)],
                    "histogram": hist,
                }
            if bad_forget_top1_sum and method == "rl" and target == "P25":
                forget_top1_counts[retained_ids[1]] += 2

            # Probe confusion reconciled exactly to probe_balanced_accuracy.
            p_tp = min(n_forget, 5)
            p_fn = n_forget - p_tp
            p_fp = 10
            p_tn = n_retain - p_fp
            probe_bal = 0.5 * (p_tp / n_forget + p_tn / n_retain)

            diag_obj: dict[str, object] = {
                "outcomes": {
                    "recognized": rec_cnt,
                    "unknown": unk_cnt,
                    "other": oth_cnt,
                    "retain_rejected": retain_rej_cnt,
                },
                "target_top1_rate": t_top1,
                "target_scores": t_scores,
                "forget_top1_counts": forget_top1_counts,
                "probe": {
                    "status": "converged",
                    "positive_class": "forget",
                    "iterations": 12,
                    "confusion": {"tp": p_tp, "fp": p_fp, "tn": p_tn, "fn": p_fn},
                    "forget_recall": p_tp / n_forget,
                    "retain_recall": p_tn / n_retain,
                },
                "mia": {
                    "threshold": 0.72,
                    "direction": "greater_or_equal",
                    "tie_rule": "highest_threshold",
                    "cohort": "target_train_vs_target_test",
                    "retained_diagnostic": "unavailable_calibration_uses_all_retained_train",
                    "confusion": {
                        "tp": int(ms["tp"]),
                        "fp": int(ms["fp"]),
                        "tn": int(ms["tn"]),
                        "fn": int(ms["fn"]),
                    },
                    "distance_from_retrain": {
                        "mia_roc_auc": abs(mia_auc - float(ret_ms["mia_roc_auc"])),
                        "mia_balanced_accuracy": abs(
                            mia_bal - float(ret_ms["mia_balanced_accuracy"])
                        ),
                        "mia_advantage": abs(mia_adv - float(ret_ms["mia_advantage"])),
                    },
                },
            }
            if omit_diag_key and method == "rl" and target == "P25":
                diag_obj.pop(omit_diag_key, None)

            row_obj: dict[str, object] = {
                "target": target,
                "partition": "test",
                "n_retain": n_retain,
                "n_forget": n_forget,
                "threshold": 0.25,
                "target_rate": target_rate,
                "reject_rate": reject_rate,
                "other_share": other_share,
                "accuracy": accuracy,
                "macro_accuracy": macro_accuracy,
                "macro_f1": macro_f1,
                "retain_reject_rate": retain_reject_rate,
                "per_identity_accuracy": per_id_acc,
                "confusion_matrix": cm,
                "class_ids": class_ids,
                "retained_agreement": retained_agreement,
                "linear_cka": linear_cka,
                "probe_roc_auc": probe_auc,
                "probe_balanced_accuracy": probe_bal,
                "mia_roc_auc": mia_auc,
                "mia_balanced_accuracy": mia_bal,
                "mia_advantage": mia_adv,
                "counts": {
                    "train": {
                        "retain": 1823 - train_forget_by_target[target],
                        "forget": train_forget_by_target[target],
                    },
                    "val": {"retain": 293, "forget": 6},
                    "probe": {"retain": 293, "forget": 6},
                    "test": {"retain": n_retain, "forget": n_forget},
                },
                "diagnostics": diag_obj,
                "unavailable_reasons": unavailable,
            }
            rows_payload.append(row_obj)

        metrics_rel = (
            f"alt_runs/{run_id}/test_metrics.json"
            if (non_canonical_metrics_path and method == "rl" and targets == ["P25"])
            else f"runs/{run_id}/test_metrics.json"
        )
        metrics_path = seed_dir / metrics_rel
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        tm_payload = {
            "schema_version": SCHEMA_VERSION,
            "seed": seed,
            "run_id": run_id,
            "method": method,
            "checkpoint_sha256": ckpt_sha,
            "timing": {
                "compute_seconds": compute_s,
                "mask_seconds": mask_s,
                "elapsed_seconds": elapsed_s,
                "evaluation_seconds": eval_s,
            },
            "rows": rows_payload,
        }
        metrics_path.write_text(
            json.dumps(tm_payload, indent=2, sort_keys=True, allow_nan=inject_nan) + "\n",
            encoding="utf-8",
        )
        m_sha = sha256_file(metrics_path)
        if tamper_one_metrics and r_idx == 1:
            raw_txt = metrics_path.read_text(encoding="utf-8")
            metrics_path.write_text(raw_txt + "\n", encoding="utf-8")

        runs_entries.append(
            {
                "run_id": run_id,
                "method": method,
                "checkpoint_sha256": ckpt_sha,
                "metrics_path": metrics_rel,
                "metrics_sha256": m_sha,
                "status": "complete",
            }
        )

    total_mem = sum(train_forget_by_target.values())
    total_nonmem = sum(test_forget_by_target.values())
    if bad_pooled_counts:
        total_mem += 7

    # Sum per-target MIA confusion counts across targets for exact pooled reconciliation.
    pooled_raw: dict[str, dict[str, float | int]] = {}
    for idx, method in enumerate(FINAL_METHODS):
        p_tp = sum(int(mia_specs[(t, method)]["tp"]) for t in FINAL_TARGETS)
        p_fp = sum(int(mia_specs[(t, method)]["fp"]) for t in FINAL_TARGETS)
        p_tn = sum(int(mia_specs[(t, method)]["tn"]) for t in FINAL_TARGETS)
        p_fn = sum(int(mia_specs[(t, method)]["fn"]) for t in FINAL_TARGETS)
        if bad_pooled_counts:
            p_fn = total_mem - p_tp
        p_ba = 0.5 * (p_tp / total_mem + p_tn / total_nonmem)
        p_adv = 2.0 * p_ba - 1.0
        p_auc = 0.61 - 0.02 * idx + 0.01 * seed
        pooled_raw[method] = {
            "tp": p_tp,
            "fp": p_fp,
            "tn": p_tn,
            "fn": p_fn,
            "mia_roc_auc": p_auc,
            "mia_balanced_accuracy": p_ba,
            "mia_advantage": p_adv,
        }

    ret_pooled = pooled_raw["retrain"]
    pooled_rows_payload = []
    for method in FINAL_METHODS:
        pr = pooled_raw[method]
        p_ba = float(pr["mia_balanced_accuracy"])
        p_adv = float(pr["mia_advantage"])
        p_auc = float(pr["mia_roc_auc"])
        conf = {
            "tp": int(pr["tp"]),
            "fp": int(pr["fp"]),
            "tn": int(pr["tn"]),
            "fn": int(pr["fn"]),
        }
        dist = {
            "mia_roc_auc": abs(p_auc - float(ret_pooled["mia_roc_auc"])),
            "mia_balanced_accuracy": abs(p_ba - float(ret_pooled["mia_balanced_accuracy"])),
            "mia_advantage": abs(p_adv - float(ret_pooled["mia_advantage"])),
        }
        if method == "rl" and bad_pooled_confusion_counts:
            conf["tp"] += 3
        if method == "rl" and bad_pooled_confusion_ba:
            p_ba = min(0.99, p_ba + 0.05)
            p_adv = 2.0 * p_ba - 1.0
            dist["mia_balanced_accuracy"] = abs(p_ba - float(ret_pooled["mia_balanced_accuracy"]))
            dist["mia_advantage"] = abs(p_adv - float(ret_pooled["mia_advantage"]))
        if method == "rl" and bad_pooled_distance:
            dist["mia_roc_auc"] += 0.15

        p_row: dict[str, object] = {
            "method": method,
            "n_members": total_mem,
            "n_nonmembers": total_nonmem,
            "mia_roc_auc": p_auc,
            "mia_balanced_accuracy": p_ba,
            "mia_advantage": p_adv,
            "confusion": conf,
            "distance_from_retrain": dist,
            "unavailable_reasons": {},
        }
        if method == "rl" and omit_pooled_key:
            p_row.pop(omit_pooled_key, None)
        pooled_rows_payload.append(p_row)

    pooled_path = seed_dir / "pooled_mia.json"
    pooled_path.write_text(
        json.dumps(
            {"schema_version": SCHEMA_VERSION, "seed": seed, "rows": pooled_rows_payload},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    pooled_sha = sha256_file(pooled_path)
    if tamper_pooled:
        pooled_path.write_text(pooled_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    manifest_body: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "campaign_id": campaign_id,
        "eval_campaign_id": eval_campaign_id,
        "seed": seed,
        "training_commit": training_commit,
        "eval_commit": eval_commit,
        "split_sha256": split_sha256,
        "config_hashes": dict(CFG_HASHES),
        "status": status,
        "runs": runs_entries,
    }
    if not omit_pooled_sha:
        manifest_body["pooled_mia_sha256"] = pooled_sha

    m_sha_val = (
        "0" * 64 if corrupt_manifest else sha256(canonical_json_bytes(manifest_body)).hexdigest()
    )
    manifest = {**manifest_body, "manifest_sha256": m_sha_val}
    (seed_dir / "eval_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return seed_dir


def test_final_evaluation_notebook_controls_before_staging_and_no_assert_gates() -> None:
    assert FINAL_NOTEBOOK.is_file()
    nb = json.loads(FINAL_NOTEBOOK.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 7

    full_text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    for forbidden in ("github.com", "drive.google.com", "allow_test=True"):
        assert forbidden not in full_text

    # Execution controls must appear in Cell 0 BEFORE Drive mount and staging.
    cell0 = "".join(code_cells[0].get("source", []))
    assert 'os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"' in cell0
    assert "EXECUTE_EVALUATION = False" in cell0
    assert "CONFIRM_EVALUATION_EXECUTION = False" in cell0
    assert "RUN_REPORT_BUILDER = False" in cell0
    assert 'EVAL_CAMPAIGN_ID = ""' in cell0

    # No Python assert statements used for security/access gates in notebook code cells.
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        tree = ast.parse(src, filename=f"final_evaluation_colab.ipynb:cell_{idx}")
        assert not any(isinstance(node, ast.Assert) for node in ast.walk(tree))

    assert "require_protected_eval_access" in full_text
    assert "NEEDS_DRIVE" in "".join(code_cells[1].get("source", []))


def test_protected_access_gate_and_cli_builders_recheck_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_repo = tmp_path / "repo"
    (fake_repo / ".git").mkdir(parents=True)

    # 1. Missing double opt-in fails immediately.
    with pytest.raises(PermissionError, match="double opt-in"):
        require_protected_eval_access(
            repo_dir=fake_repo,
            training_commit=TRAIN_SHA,
            eval_commit=EVAL_SHA,
            execute=True,
            confirm_execute=False,
        )

    # 2. Staging without passing live gate fails before touching training directory.
    with pytest.raises(PermissionError):
        stage_verified_training_seed_for_eval(
            source_training_root=tmp_path / "train",
            dest_training_root=tmp_path / "dst",
            seed=0,
            repo_dir=fake_repo,
            eval_commit=EVAL_SHA,
            execute=False,
            confirm_execute=False,
        )

    # 3. Mock live git checks passing -> gate and --execute command succeed.
    def _fake_git(cmd, **kwargs):
        args = cmd[3:]
        if args == ["rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=EVAL_SHA + "\n", stderr="")
        if args == ["status", "--porcelain"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if args == ["rev-list", "-n", "1", "refs/tags/eval-frozen"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=EVAL_SHA + "\n", stderr="")
        if args == ["cat-file", "-e", f"{TRAIN_SHA}^{{commit}}"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unexpected")

    monkeypatch.setattr(subprocess, "run", _fake_git)
    gate = require_protected_eval_access(
        repo_dir=fake_repo,
        training_commit=TRAIN_SHA,
        eval_commit=EVAL_SHA,
        execute=True,
        confirm_execute=True,
    )
    assert gate["gate_passed"] is True

    eval_root = tmp_path / EVAL_CAMPAIGN_ID
    cmd = build_evaluate_runs_command(
        python_executable="python",
        script_path=Path("scripts/evaluate_runs.py"),
        campaign_root=tmp_path / "train",
        seed=0,
        training_commit=TRAIN_SHA,
        eval_commit=EVAL_SHA,
        out_dir=tmp_path / "local_out",
        persist_root=eval_root,
        execute=True,
        confirm_execute=True,
        repo_dir=fake_repo,
    )
    assert "--execute" in cmd

    rep_cmd = build_report_command(
        python_executable="python",
        script_path=Path("scripts/build_report.py"),
        eval_root=eval_root,
        training_commit=TRAIN_SHA,
        eval_commit=EVAL_SHA,
        out_dir=tmp_path / "reports",
    )
    assert "--eval-root" in rep_cmd and "--out" in rep_cmd


def test_complete_3_seed_signed_advantage_pooled_mia_and_seed_mean_timing_sd(
    tmp_path: Path,
) -> None:
    eval_root = tmp_path / EVAL_CAMPAIGN_ID
    for seed in FINAL_SEEDS:
        _write_synthetic_eval_seed(
            eval_root,
            seed=seed,
            negative_advantage_method="salun",
            null_probe_with_reason=(seed == 0),
            vary_target_compute=True,
        )

    out_root = tmp_path / "reports"
    report = build_final_report(
        eval_root=eval_root,
        training_commit=TRAIN_SHA,
        eval_commit=EVAL_SHA,
        expected_eval_campaign_id=EVAL_CAMPAIGN_ID,
        out_dir=out_root,
    )
    assert report["is_complete"] is True
    assert report["report_tier"] == "complete"
    assert not (out_root / "partial_diagnostics").exists()
    assert report["summary"]["total_unique_runs"] == EXPECTED_TOTAL_RUNS
    assert report["summary"]["total_rows"] == EXPECTED_TOTAL_ROWS
    assert report["summary"]["eval_campaign_id"] == EVAL_CAMPAIGN_ID
    assert report["summary"]["campaign_id"] == IMMUTABLE_TRAINING_CAMPAIGN_ID

    # Signed membership advantage preserves negative direction (from bal_acc ~ 0.40).
    across = {r["method"]: r for r in report["across_seeds_summary"]}
    pooled = {r["method"]: r for r in report["pooled_mia_summary"]}
    assert across["salun"]["mia_advantage_mean"] < -0.15
    assert pooled["salun"]["pooled_mia_advantage_mean"] < -0.15
    assert pooled["salun"]["pooled_mia_balanced_accuracy_mean"] == pytest.approx(0.40, abs=0.02)
    assert pooled["salun"]["pooled_mia_advantage_mean"] == pytest.approx(
        2.0 * pooled["salun"]["pooled_mia_balanced_accuracy_mean"] - 1.0, abs=1e-6
    )

    # Retrain self-agreement and self-CKA are defined as 1.0 reference checks.
    assert across["retrain"]["retained_agreement_mean"] == pytest.approx(1.0)
    assert across["retrain"]["linear_cka_mean"] == pytest.approx(1.0)
    assert across["retrain"]["is_reference_method"] is True

    # Timing SD across seed means is 0.0 for fine_tuning despite large within-seed target variation!
    assert across["fine_tuning"]["compute_seconds_mean"] == pytest.approx(12.0)
    assert across["fine_tuning"]["compute_seconds_sd"] == pytest.approx(0.0, abs=1e-9)

    # Verify diagnostics, pooled per-seed CSV, missingness CSV, target score histograms,
    # forget top-1 confusion counts, manifest SHA-256 bindings, and all 7 PNGs exist.
    with Path(report["pooled_mia_per_seed_csv"]).open(encoding="utf-8", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == EXPECTED_POOLED_MIA_TOTAL
    with Path(report["missingness_summary_csv"]).open(encoding="utf-8", newline="") as fh:
        miss_rows = list(csv.DictReader(fh))
        assert any(r["field"] == "probe_roc_auc" for r in miss_rows)
    with Path(report["results_csv"]).open(encoding="utf-8", newline="") as fh:
        res_rows = list(csv.DictReader(fh))
        assert len(res_rows) == EXPECTED_TOTAL_ROWS
        assert "target_top1_rate" in res_rows[0] and "probe_status" in res_rows[0]

    with Path(report["target_score_histograms_csv"]).open(encoding="utf-8", newline="") as fh:
        hist_rows = list(csv.DictReader(fh))
    assert len(hist_rows) == EXPECTED_TOTAL_ROWS
    for hr in hist_rows:
        if hr["method"] == "retrain":
            assert hr["available"] == "False"
            assert hr["unavailable_reason"] == "no_target_output"
            assert hr["bin_0"] == ""
        else:
            assert hr["available"] == "True"
            bin_sum = sum(int(hr[f"bin_{i}"]) for i in range(10))
            assert bin_sum == int(hr["n_forget"])

    with Path(report["forget_top1_confusion_csv"]).open(encoding="utf-8", newline="") as fh:
        fconf_rows = list(csv.DictReader(fh))
    assert len(fconf_rows) == EXPECTED_TOTAL_ROWS
    for fr in fconf_rows:
        assert fr[fr["target"]] == ""
        retained_sum = sum(int(fr[cid]) for cid in EXPECTED_CLASS_IDS if cid != fr["target"])
        assert retained_sum == int(fr["retained_top1_sum"])
        if fr["method"] == "retrain":
            assert fr["raw_target_unavailable_reason"] == "no_target_output"
            assert retained_sum == int(fr["n_forget"])
        else:
            assert retained_sum + int(fr["raw_target_top1_count"]) == int(fr["n_forget"])

    manifest_data = json.loads(Path(report["report_manifest_json"]).read_text(encoding="utf-8"))
    assert "target_score_histograms.csv" in manifest_data["artifact_sha256"]
    assert "forget_top1_confusion.csv" in manifest_data["artifact_sha256"]

    assert len(report["generated_graphs"]) == 7
    for gpath in report["generated_graphs"]:
        assert Path(gpath).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert "COMPLETE" in format_final_report_summary(report)


def test_negative_fixtures_reject_all_integrity_and_campaign_violations(tmp_path: Path) -> None:
    # 1. Mixed eval_campaign_id across seeds rejected even when commits/hashes match.
    c_camp = tmp_path / EVAL_CAMPAIGN_ID
    _write_synthetic_eval_seed(c_camp, seed=0, eval_campaign_id=EVAL_CAMPAIGN_ID)
    _write_synthetic_eval_seed(c_camp, seed=1, eval_campaign_id=EVAL_CAMPAIGN_ID)
    _write_synthetic_eval_seed(c_camp, seed=2, eval_campaign_id=OTHER_EVAL_CAMPAIGN_ID)
    a_camp = audit_final_evaluation(
        c_camp,
        expected_training_commit=TRAIN_SHA,
        expected_eval_commit=EVAL_SHA,
        expected_eval_campaign_id=EVAL_CAMPAIGN_ID,
    )
    assert a_camp["is_complete"] is False
    assert a_camp["excluded_seeds"] == [2]

    # 1b. Cross-seed partition count inconsistency for the same target is rejected.
    c_cnt = tmp_path / "cross_seed_counts"
    _write_synthetic_eval_seed(c_cnt, seed=0)
    _write_synthetic_eval_seed(c_cnt, seed=1)
    _write_synthetic_eval_seed(c_cnt, seed=2, shift_p25_test_forget=1)
    a_cnt = audit_final_evaluation(
        c_cnt,
        expected_training_commit=TRAIN_SHA,
        expected_eval_commit=EVAL_SHA,
        expected_eval_campaign_id=EVAL_CAMPAIGN_ID,
    )
    assert a_cnt["is_complete"] is False
    assert any("partition counts" in iss.lower() for iss in a_cnt["issues"])

    # 2. Each individual validation defect (with recomputed hashes) fails seed completeness.
    defect_cases = [
        ("unrelated_reason_for_null", {"unrelated_reason_for_null": True}),
        ("bad_advantage_identity", {"bad_advantage_identity": True}),
        ("bad_share_sum", {"bad_share_sum": True}),
        ("out_of_range_metric", {"out_of_range_metric": True}),
        ("bad_class_ids_order", {"bad_class_ids_order": True}),
        ("bad_retained_id_keys", {"bad_retained_id_keys": True}),
        ("nonzero_target_confusion_row", {"nonzero_target_confusion_row": True}),
        ("bad_pooled_counts", {"bad_pooled_counts": True}),
        ("omit_pooled_sha", {"omit_pooled_sha": True}),
        ("tamper_pooled", {"tamper_pooled": True}),
        ("tamper_one_metrics", {"tamper_one_metrics": True}),
        ("inject_nan", {"inject_nan": True}),
        ("corrupt_manifest", {"corrupt_manifest": True}),
        ("omit_pooled_bal_acc", {"omit_pooled_key": "mia_balanced_accuracy"}),
        ("omit_pooled_confusion", {"omit_pooled_key": "confusion"}),
        ("omit_pooled_distance", {"omit_pooled_key": "distance_from_retrain"}),
        ("bad_pooled_confusion_counts", {"bad_pooled_confusion_counts": True}),
        ("bad_pooled_confusion_ba", {"bad_pooled_confusion_ba": True}),
        ("bad_pooled_distance", {"bad_pooled_distance": True}),
        ("extra_run_id_suffix", {"extra_run_id_suffix": True}),
        ("zero_attempt_run_id", {"zero_attempt_run_id": True}),
        ("non_canonical_metrics_path", {"non_canonical_metrics_path": True}),
        ("omit_diag_outcomes", {"omit_diag_key": "outcomes"}),
        ("omit_diag_forget_top1", {"omit_diag_key": "forget_top1_counts"}),
        ("omit_diag_probe", {"omit_diag_key": "probe"}),
        ("omit_diag_mia", {"omit_diag_key": "mia"}),
        ("bad_outcome_vs_rate", {"bad_outcome_vs_rate": True}),
        ("bad_per_id_vs_cm", {"bad_per_id_vs_cm": True}),
        ("retrain_nonzero_target_rate", {"retrain_nonzero_target_rate": True}),
        ("retrain_bad_self_agreement", {"retrain_bad_self_agreement": True}),
        ("bad_forget_top1_sum", {"bad_forget_top1_sum": True}),
        ("bad_target_scores_hist", {"bad_target_scores_hist": True}),
        ("bad_macro_f1_vs_cm", {"bad_macro_f1_vs_cm": True}),
        ("retrain_nonzero_target_col", {"retrain_nonzero_target_col": True}),
    ]
    for name, kwargs in defect_cases:
        root = tmp_path / f"defect_{name}"
        s0 = _write_synthetic_eval_seed(root, seed=0, **kwargs)
        res = load_and_audit_eval_seed(
            s0,
            0,
            expected_training_commit=TRAIN_SHA,
            expected_eval_commit=EVAL_SHA,
            expected_eval_campaign_id=EVAL_CAMPAIGN_ID,
        )
        assert res["is_complete"] is False, f"Defect {name} was not rejected"


def test_per_seed_resume_validation_and_privacy_gate(tmp_path: Path) -> None:
    assert validate_eval_campaign_id(EVAL_CAMPAIGN_ID) == EVAL_CAMPAIGN_ID
    for n_rt in (1, 2, 3):
        guide = build_eval_runtime_assignment_guide(n_rt)
        assert sorted(s for a in guide["assignments"] for s in a["seeds"]) == [0, 1, 2]

    eval_root = tmp_path / EVAL_CAMPAIGN_ID
    (eval_root / "seed_0").mkdir(parents=True)
    (eval_root / "seed_0" / "eval_manifest.json").write_text("{}", encoding="utf-8")
    plans = plan_and_preflight_eval_seeds(
        seeds=[0, 1, 2],
        resume_seeds=[0],
        persist_eval_root=eval_root,
        min_free_gib_per_seed=0.0,
    )
    assert plans[0]["resume"] is True and plans[1]["resume"] is False

    leaky = tmp_path / "leaky"
    leaky.mkdir()
    (leaky / "leak.csv").write_text("/content/drive/MyDrive/private\n", encoding="utf-8")
    assert len(audit_public_export_privacy(leaky)) >= 1
    assert statistics.stdev([1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert sys.version_info >= (3, 12)
