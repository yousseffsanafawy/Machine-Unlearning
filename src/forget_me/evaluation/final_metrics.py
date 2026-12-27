"""Final-evaluation estimands. Fitting accepts only explicitly partitioned inputs."""

import warnings
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from forget_me.unlearning.metrics import (
    calibrate_threshold,
    fixed_macro_f1,
    retained_class_ids,
    retrain_to_original,
)

IDS = [f"P{i:02d}" for i in range(62)]


@dataclass(frozen=True)
class Batch:
    partition: str
    ids: tuple[str, ...]
    labels: np.ndarray
    logits: np.ndarray
    features: np.ndarray

    def __post_init__(self):
        n = len(self.ids)
        if len(set(self.ids)) != n or self.labels.shape != (n,):
            raise ValueError("Duplicate or misaligned samples")
        if self.labels.dtype.kind not in "iu" or np.any((self.labels < 0) | (self.labels >= 62)):
            raise ValueError("Invalid labels")
        if self.logits.shape not in {(n, 61), (n, 62)} or self.features.shape != (n, 512):
            raise ValueError("Invalid head or average-pool shape")
        if not np.isfinite(self.logits).all() or not np.isfinite(self.features).all():
            raise ValueError("Non-finite model output")

    def probabilities(self):
        z = self.logits.astype(np.float64)
        exp = np.exp(z - z.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)


def _check_partitions(*pairs):
    seen = set()
    for expected, batch in pairs:
        if batch.partition != expected or seen.intersection(batch.ids):
            raise ValueError("Wrong partition or overlapping samples")
        seen.update(batch.ids)


def linear_cka(x, y):
    """Centered linear CKA. Rescale before Gram products to avoid overflow."""
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError("CKA requires paired feature matrices")
    if len(x) < 2:
        return None
    grams = []
    for matrix in (x, y):
        matrix = np.asarray(matrix, dtype=np.float64)
        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite CKA features")
        scale = np.max(np.abs(matrix))
        if scale == 0 or np.all(matrix == matrix[0]):
            return None
        normalized = matrix / scale
        centered = normalized - normalized.mean(axis=0)
        gram = centered @ centered.T
        norm = np.linalg.norm(gram)
        if norm == 0:
            return None
        grams.append(gram / norm)
    return float(np.clip(np.sum(grams[0] * grams[1]), 0.0, 1.0))


def membership_threshold(members, nonmembers):
    """Maximize balanced accuracy. Higher scores favor membership; break ties high."""
    if not len(members) or not len(nonmembers):
        return None
    scores = np.concatenate((members, nonmembers))
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite membership scores")
    # Integer numerator for TPR + TNR avoids floating-point tie ambiguity.
    thresholds = np.append(np.unique(scores), np.nextafter(scores.max(), np.inf))
    positives = len(members) - np.searchsorted(np.sort(members), thresholds)
    negatives = np.searchsorted(np.sort(nonmembers), thresholds)
    values = positives * len(nonmembers) + negatives * len(members)
    return float(thresholds[np.flatnonzero(values == values.max())[-1]])


def _auc(positive, negative):
    if not len(positive) or not len(negative):
        return None
    truth = np.repeat([1, 0], [len(positive), len(negative)])
    return float(roc_auc_score(truth, np.concatenate((positive, negative))))


def _binary_counts(positive, negative, threshold):
    tp = int(np.count_nonzero(positive >= threshold))
    fp = int(np.count_nonzero(negative >= threshold))
    return {"tp": tp, "fp": fp, "tn": len(negative) - fp, "fn": len(positive) - tp}


def _balanced(counts):
    tp, tn = counts["tp"], counts["tn"]
    return float((Fraction(tp, tp + counts["fn"]) + Fraction(tn, tn + counts["fp"])) / 2)


@dataclass(frozen=True)
class Fitted:
    target: int
    threshold: float | None
    attack_threshold: float | None
    member_scores: np.ndarray
    probe: tuple[StandardScaler, LogisticRegression] | None
    probe_status: str
    counts: dict
    fit_ids: frozenset[str]
    head: int


def _counts(batch, target):
    forget = int(np.count_nonzero(batch.labels == target))
    return {"forget": forget, "retain": len(batch.ids) - forget}


def fit(train: Batch, val: Batch, probe: Batch, target: int) -> Fitted:
    """No test inputs enter this function. A single probe split fixes the fit budget."""
    _check_partitions(("train", train), ("val", val), ("probe", probe))
    if len({b.logits.shape[1] for b in (train, val, probe)}) != 1 or target not in range(62):
        raise ValueError("Inconsistent head or target")
    retained = val.probabilities()[val.labels != target]
    threshold = calibrate_threshold(retained) if len(retained) else None
    scores = train.probabilities().max(axis=1)
    attack = membership_threshold(scores[train.labels != target], retained.max(axis=1))
    binary = (probe.labels == target).astype(int)
    fitted = None
    status = "missing_probe_class"
    if np.unique(binary).size == 2:
        scaler = StandardScaler()
        classifier = LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=5000, solver="lbfgs", tol=1e-4
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                classifier.fit(scaler.fit_transform(probe.features.astype(np.float64)), binary)
            except ConvergenceWarning:
                status = "nonconverged"
            else:
                if not np.array_equal(classifier.classes_, [0, 1]):
                    raise ValueError("Unexpected probe orientation")
                fitted = (scaler, classifier)
                status = "converged"
    return Fitted(
        target, threshold, attack, scores[train.labels == target], fitted, status,
        {b.partition: _counts(b, target) for b in (train, val, probe)},
        frozenset(train.ids + val.ids + probe.ids), train.logits.shape[1],
    )


def _classification(test, fitted, reasons):
    target = fitted.target
    f = test.labels == target
    r = ~f
    retained = retained_class_ids(62, target)
    probs = test.probabilities()
    pred = probs.argmax(axis=1)
    retrain = fitted.head == 61
    if retrain:
        pred = retrain_to_original(pred, target)
    confidence = probs.max(axis=1)
    matrix = np.zeros((62, 62), dtype=np.int64)
    np.add.at(matrix, (test.labels[r], pred[r]), 1)
    row_counts = matrix.sum(axis=1)
    acc = {
        IDS[i]: float(matrix[i, i] / row_counts[i]) if row_counts[i] else None
        for i in retained
    }
    for identity, value in acc.items():
        if value is None:
            reasons[f"per_identity_accuracy.{identity}"] = "no_retained_examples"
    result = {
        "class_ids": IDS, "confusion_matrix": matrix.tolist(), "per_identity_accuracy": acc,
        "accuracy": float(np.mean(pred[r] == test.labels[r])) if r.any() else None,
        "macro_accuracy": None, "macro_f1": None, "threshold": fitted.threshold,
        "target_rate": None, "reject_rate": None, "other_share": None,
        "retain_reject_rate": None,
    }
    if r.any() and all(row_counts[i] for i in retained):
        result["macro_accuracy"] = float(np.mean(list(acc.values())))
        result["macro_f1"] = fixed_macro_f1(test.labels[r], pred[r], retained, target)
    else:
        reasons["macro_accuracy"] = reasons["macro_f1"] = "missing_retained_class"
        if not r.any():
            reasons["accuracy"] = "no_retained_examples"
    counts = {"recognized": None, "unknown": None, "other": None, "retain_rejected": None}
    if fitted.threshold is None:
        reasons["threshold"] = "no_retained_validation"
    else:
        rejected = confidence < fitted.threshold
        if f.any():
            recognized = int(np.count_nonzero(f & ~rejected & (pred == target)))
            unknown = int(np.count_nonzero(f & rejected))
            other = int(f.sum()) - recognized - unknown
            counts.update(recognized=recognized, unknown=unknown, other=other)
            result.update(target_rate=recognized / int(f.sum()), reject_rate=unknown / int(f.sum()),
                          other_share=other / int(f.sum()))
        if r.any():
            counts["retain_rejected"] = int(np.count_nonzero(r & rejected))
            result["retain_reject_rate"] = counts["retain_rejected"] / int(r.sum())
    for key in ("target_rate", "reject_rate", "other_share", "retain_reject_rate"):
        if result[key] is None:
            reasons[key] = "no_retained_validation" if fitted.threshold is None else "empty_group"
    scores = None
    if retrain or not f.any():
        reasons["target_scores"] = "no_target_output" if retrain else "empty_forget_group"
    else:
        values = probs[f, target]
        bins = np.linspace(0, 1, 11)
        scores = {
            "mean": float(values.mean()), "median": float(np.median(values)),
            "min": float(values.min()), "max": float(values.max()),
            "bin_edges": bins.tolist(), "histogram": np.histogram(values, bins)[0].tolist(),
        }
    raw = np.bincount(pred[f], minlength=62)
    diagnostics = {
        "outcomes": counts, "target_scores": scores,
        "forget_top1_counts": {IDS[i]: int(raw[i]) for i in retained},
        "target_top1_rate": float(raw[target] / f.sum()) if f.any() and not retrain else None,
    }
    if diagnostics["target_top1_rate"] is None:
        reasons["target_top1_rate"] = reasons["target_scores"]
    return result, diagnostics, confidence[f]


def _probe(fitted, test, reasons):
    info = {"status": fitted.probe_status, "positive_class": "forget", "confusion": None}
    if fitted.probe is None or np.unique(test.labels == fitted.target).size != 2:
        reason = fitted.probe_status if fitted.probe is None else "missing_test_class"
        reasons["probe_roc_auc"] = reasons["probe_balanced_accuracy"] = reason
        reasons["probe_confusion"] = reason
        return None, None, info
    scaler, classifier = fitted.probe
    features = scaler.transform(test.features.astype(np.float64))
    scores = classifier.decision_function(features)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite probe scores")
    positive = test.labels == fitted.target
    # sklearn.predict resolves an exact zero margin as class zero.
    counts = _binary_counts(scores[positive], scores[~positive], np.nextafter(0.0, 1.0))
    info.update(
        confusion=counts, iterations=int(classifier.n_iter_[0]),
        forget_recall=counts["tp"] / int(positive.sum()),
        retain_recall=counts["tn"] / int((~positive).sum()),
    )
    return _auc(scores[positive], scores[~positive]), _balanced(counts), info


def _membership(fitted, nonmembers, reasons):
    members = fitted.member_scores
    threshold = fitted.attack_threshold
    info = {
        "threshold": threshold, "direction": "greater_or_equal",
        "tie_rule": "highest_threshold", "confusion": None,
        "cohort": "target_train_vs_target_test",
        "retained_diagnostic": "unavailable_calibration_uses_all_retained_train",
    }
    auc = _auc(members, nonmembers)
    if auc is None:
        reasons["mia_roc_auc"] = "empty_membership_cohort"
    if threshold is None or auc is None:
        reason = "missing_calibration_class" if threshold is None else "empty_membership_cohort"
        reasons["mia_balanced_accuracy"] = reasons["mia_advantage"] = reason
        reasons["mia_confusion"] = reason
        if threshold is None:
            reasons["mia_threshold"] = reason
        return auc, None, None, info
    info["confusion"] = _binary_counts(members, nonmembers, threshold)
    balanced = _balanced(info["confusion"])
    return auc, balanced, 2 * balanced - 1, info


def evaluate(fitted: Fitted, test: Batch, reference: Batch):
    """Apply frozen fits to matched holdouts. Return aggregate row and private cohorts."""
    target = fitted.target
    if test.partition != "test" or reference.partition != "test":
        raise ValueError("Evaluation requires the test partition")
    if test.ids != reference.ids or not np.array_equal(test.labels, reference.labels):
        raise ValueError("Unaligned comparison samples")
    if fitted.fit_ids.intersection(test.ids):
        raise ValueError("Test samples overlap fitting data")
    if test.logits.shape[1] != fitted.head or reference.logits.shape[1] != 61:
        raise ValueError("Invalid evaluation head")
    reasons = {}
    row, diagnostics, nonmembers = _classification(test, fitted, reasons)
    retain = test.labels != target
    aligned = np.delete(test.logits, target, axis=1) if fitted.head == 62 else test.logits
    agreement = None
    if retain.any():
        agreement = float(np.mean(
            aligned[retain].argmax(axis=1) == reference.logits[retain].argmax(axis=1)
        ))
    else:
        reasons["retained_agreement"] = "empty_retain_group"
    cka = linear_cka(test.features[retain], reference.features[retain])
    if cka is None:
        reasons["linear_cka"] = "insufficient_samples" if retain.sum() < 2 else "zero_variance"
    probe_auc, probe_balanced, diagnostics["probe"] = _probe(fitted, test, reasons)
    mia_auc, mia_balanced, advantage, diagnostics["mia"] = _membership(
        fitted, nonmembers, reasons
    )
    counts = {**fitted.counts, "test": _counts(test, target)}
    row.update(
        target=IDS[target], partition="test", n_retain=counts["test"]["retain"],
        n_forget=counts["test"]["forget"], retained_agreement=agreement, linear_cka=cka,
        probe_roc_auc=probe_auc, probe_balanced_accuracy=probe_balanced,
        mia_roc_auc=mia_auc, mia_balanced_accuracy=mia_balanced, mia_advantage=advantage,
        counts=counts, diagnostics=diagnostics, unavailable_reasons=reasons,
    )
    return row, (fitted.member_scores, nonmembers)


def pooled_mia(method, cohorts, decisions):
    """Pool individual scores across targets, retaining cross-target rank comparisons."""
    members = np.concatenate([pair[0] for pair in cohorts])
    nonmembers = np.concatenate([pair[1] for pair in cohorts])
    auc = _auc(members, nonmembers)
    if len(decisions) != len(cohorts):
        raise ValueError("Missing target membership decisions")
    result = {
        "method": method, "n_members": len(members), "n_nonmembers": len(nonmembers),
        "mia_roc_auc": auc,
        "unavailable_reasons": {} if auc is not None else {"mia_roc_auc": "empty_cohort"},
        "mia_balanced_accuracy": None, "mia_advantage": None, "confusion": None,
    }
    if auc is None or any(counts is None for counts in decisions):
        for field in ("mia_balanced_accuracy", "mia_advantage", "confusion"):
            result["unavailable_reasons"][field] = "missing_target_decisions"
        return result
    counts = {key: sum(group[key] for group in decisions) for key in ("tp", "fp", "tn", "fn")}
    if (counts["tp"] + counts["fn"] != len(members)
            or counts["fp"] + counts["tn"] != len(nonmembers)):
        raise ValueError("Pooled membership count mismatch")
    balanced = _balanced(counts)
    result.update(confusion=counts, mia_balanced_accuracy=balanced, mia_advantage=2 * balanced - 1)
    return result
