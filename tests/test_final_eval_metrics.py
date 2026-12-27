"""Synthetic, partition-aware checks for the frozen scientific definitions."""

import warnings
from dataclasses import replace

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from forget_me.evaluation import final_metrics as metrics
from forget_me.evaluation.final_metrics import Batch, evaluate, fit, linear_cka


def batch(partition, labels, head=62):
    labels = np.array(labels, dtype=np.int64)
    logits = np.zeros((len(labels), head))
    features = np.zeros((len(labels), 512))
    features[:, 0] = labels == 25
    features[:, 1] = labels
    return Batch(partition, tuple(f"{partition}-{i}" for i in range(len(labels))),
                 labels, logits, features)


def partitions(head=62):
    return tuple(batch(p, [0, 25, 24, 26, 61], head) for p in ("train", "val", "probe"))


def test_retained_mapping_confusion_and_agreement():
    labels = [i for i in range(62) if i != 25] + [25, 25, 25]
    model = batch("test", labels)
    reference = batch("test", labels, 61)
    for i, label in enumerate(labels[:61]):
        reference.logits[i, label - int(label > 25)] = 5
        model.logits[i, label] = 5
    model.logits[25, 25] = 10  # True P26, target takes top-1, P26 wins after dropping target.
    model.logits[61, 25] = 5
    model.logits[62, 61] = 5
    # The final forget example is uniform and falls below the threshold.
    fitted = replace(fit(*partitions(), 25), threshold=0.5)
    row, _ = evaluate(fitted, model, reference)
    assert row["retained_agreement"] == 1
    assert row["accuracy"] == pytest.approx(60 / 61)
    assert row["macro_accuracy"] == pytest.approx(60 / 61)
    assert row["macro_f1"] == pytest.approx(60 / 61)
    assert row["per_identity_accuracy"]["P26"] == 0
    assert row["confusion_matrix"][26][25] == 1
    assert sum(map(sum, row["confusion_matrix"])) == 61
    assert row["diagnostics"]["outcomes"] == {
        "recognized": 1, "unknown": 1, "other": 1, "retain_rejected": 0,
    }
    assert row["diagnostics"]["forget_top1_counts"]["P61"] == 1
    assert sum(row["diagnostics"]["target_scores"]["histogram"]) == 3
    row, _ = evaluate(fit(*partitions(61), 25), reference, reference)
    assert row["accuracy"] == row["retained_agreement"] == 1
    assert row["linear_cka"] == pytest.approx(1)
    assert row["confusion_matrix"][61][61] == row["confusion_matrix"][26][26] == 1
    assert row["target_rate"] == 0 and row["diagnostics"]["target_scores"] is None
    assert row["unavailable_reasons"]["target_scores"] == "no_target_output"
    assert row["unavailable_reasons"]["target_top1_rate"] == "no_target_output"


def test_reference_self_comparison_undefined_reasons():
    fitted = fit(*partitions(61), 25)
    reference = batch("test", [25], 61)
    row, _ = evaluate(fitted, reference, reference)
    assert row["retained_agreement"] is row["linear_cka"] is None
    assert row["unavailable_reasons"]["retained_agreement"] == "empty_retain_group"
    assert row["unavailable_reasons"]["linear_cka"] == "insufficient_samples"
    reference = batch("test", [25, 0, 1], 61)
    reference.features.fill(0)
    row, _ = evaluate(fitted, reference, reference)
    assert row["retained_agreement"] == 1 and row["linear_cka"] is None
    assert row["unavailable_reasons"]["linear_cka"] == "zero_variance"


def test_threshold_equality_and_separate_rejection():
    train, val, probe = partitions()
    val.logits[:, 25] = 3
    test = batch("test", [25, 24, 26])
    test.logits[0, 25] = 3
    test.logits[1, 24] = 1
    fitted = fit(train, val, probe, 25)
    row, _ = evaluate(fitted, test, batch("test", [25, 24, 26], 61))
    assert row["target_rate"] == 1
    assert row["retain_reject_rate"] == 1
    assert row["accuracy"] == 0.5
    assert row["macro_f1"] is None and "macro_f1" in row["unavailable_reasons"]
    val.logits[1, 25] = 100
    train.logits[1, 25] = 100
    again = fit(train, val, probe, 25)
    assert again.threshold == fitted.threshold
    assert again.attack_threshold == fitted.attack_threshold


def test_isolation_and_sample_alignment():
    train, val, probe = partitions()
    test = batch("test", [25, 0, 1])
    reference = batch("test", [25, 0, 1], 61)
    for inputs in ((test, val, probe), (train, test, probe), (train, val, test)):
        with pytest.raises(ValueError, match="partition"):
            fit(*inputs, 25)
    with pytest.raises(ValueError, match="overlapping"):
        fit(train, val, replace(probe, ids=train.ids), 25)
    fitted = fit(train, val, probe, 25)
    with pytest.raises(ValueError, match="overlap"):
        evaluate(fitted, replace(test, ids=train.ids[:3]), replace(reference, ids=train.ids[:3]))
    with pytest.raises(ValueError, match="Unaligned"):
        evaluate(fitted, test, replace(reference, ids=reference.ids[::-1]))
    with pytest.raises(ValueError, match="Unaligned"):
        evaluate(fitted, test, replace(reference, labels=np.array([0, 25, 1])))
    with pytest.raises(ValueError, match="Non-finite"):
        replace(test, features=np.full((3, 512), np.nan))


def test_linear_cka_invariance_and_degenerate_inputs():
    x = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    rotated = x[:, ::-1] * 4 + [5, -8]
    assert linear_cka(x, rotated) == pytest.approx(1)
    assert linear_cka(x * 1e200, rotated * 1e-200) == pytest.approx(1)
    assert linear_cka(x, np.array([[1.], [1.], [-1.], [-1.]])) == pytest.approx(0)
    assert linear_cka(x, np.ones_like(x)) is None
    assert linear_cka(x[:1], x[:1]) is None
    with pytest.raises(ValueError, match="paired"):
        linear_cka(x, x[:2])


def test_probe_only_scaler_and_positive_orientation():
    train, val, probe = partitions()
    train.features[:] = 1000
    val.features[:] = -500
    probe.features[:, 1] = 0
    fitted = fit(train, val, probe, 25)
    scaler, classifier = fitted.probe
    assert np.array_equal(scaler.mean_, probe.features.mean(axis=0))
    assert classifier.C == 1 and classifier.class_weight == "balanced"
    assert classifier.max_iter == 5000 and classifier.classes_.tolist() == [0, 1]
    test = batch("test", [0, 25, 24, 61])
    test.features[:, 1] = 500
    row, _ = evaluate(fitted, test, batch("test", [0, 25, 24, 61], 61))
    assert row["probe_roc_auc"] == row["probe_balanced_accuracy"] == 1
    assert np.array_equal(scaler.mean_, probe.features.mean(axis=0))
    assert row["diagnostics"]["probe"]["confusion"] == {"tp": 1, "fp": 0, "tn": 3, "fn": 0}


def test_probe_nonconvergence_and_missing_class(monkeypatch):
    train, val, probe = partitions()
    test, reference = batch("test", [25, 0]), batch("test", [25, 0], 61)
    fitted = fit(train, val, batch("probe", [0, 1]), 25)
    row, _ = evaluate(fitted, test, reference)
    assert row["probe_roc_auc"] is None
    assert row["unavailable_reasons"]["probe_roc_auc"] == "missing_probe_class"

    def warn(*args, **kwargs):
        warnings.warn("fixture", ConvergenceWarning, stacklevel=2)

    monkeypatch.setattr(metrics.LogisticRegression, "fit", warn)
    row, _ = evaluate(fit(train, val, probe, 25), test, reference)
    assert row["probe_balanced_accuracy"] is None
    assert row["diagnostics"]["probe"]["status"] == "nonconverged"


def test_missing_calibration_and_test_cohort():
    train, _, probe = partitions()
    fitted = fit(train, batch("val", [25]), probe, 25)
    row, _ = evaluate(fitted, batch("test", [25, 0]), batch("test", [25, 0], 61))
    assert row["threshold"] is None and row["target_rate"] is None
    assert row["mia_roc_auc"] is not None and row["mia_balanced_accuracy"] is None
    assert row["unavailable_reasons"]["mia_threshold"] == "missing_calibration_class"
    row, _ = evaluate(fit(*partitions(), 25), batch("test", [0]), batch("test", [0], 61))
    assert row["mia_roc_auc"] is None and row["probe_roc_auc"] is None
    assert row["unavailable_reasons"]["probe_roc_auc"] == "missing_test_class"


def test_membership_ties_auc_pooling_and_advantage():
    assert metrics.membership_threshold(np.array([0.5]), np.array([0.5])) > 0.5
    assert metrics.membership_threshold(np.array([0.8]), np.array([0.2])) == 0.8
    assert metrics.membership_threshold([], [0.1]) is None
    groups = [(np.array([0.9]), np.array([0.8])), (np.array([0.2]), np.array([0.1]))]
    decisions = [{"tp": 1, "fp": 0, "tn": 1, "fn": 0}] * 2
    result = metrics.pooled_mia("rl", groups, decisions)
    assert result["mia_roc_auc"] == 0.75  # Each separate AUC is 1.
    assert result["mia_balanced_accuracy"] == result["mia_advantage"] == 1
    # Pooled threshold metrics use counts, including a below-chance decision.
    negative = metrics.pooled_mia(
        "rl", [(np.arange(5), np.arange(5))], [{"tp": 2, "fp": 3, "tn": 2, "fn": 3}]
    )
    assert negative["mia_balanced_accuracy"] == pytest.approx(0.4)
    assert negative["mia_advantage"] == pytest.approx(-0.2)
    missing = metrics.pooled_mia("rl", groups, [decisions[0], None])
    assert missing["mia_roc_auc"] == 0.75 and missing["mia_advantage"] is None
    assert "mia_advantage" in missing["unavailable_reasons"]
    assert result["n_members"] == result["n_nonmembers"] == 2
    fitted = replace(fit(*partitions(), 25), attack_threshold=0.5, member_scores=np.array([0.1]))
    test = batch("test", [25, 0])
    test.logits[0, 25] = 8
    row, _ = evaluate(fitted, test, batch("test", [25, 0], 61))
    assert row["mia_roc_auc"] == row["mia_balanced_accuracy"] == 0
    assert row["mia_advantage"] == -1
    assert row["diagnostics"]["mia"]["confusion"] == {"tp": 0, "fp": 1, "tn": 0, "fn": 1}
