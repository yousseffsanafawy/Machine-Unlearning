"""Option B audit. A candidate's own metadata cannot establish its trust."""

import json
import math
from pathlib import Path

import torch
import yaml

from forget_me.models.resnet import build_model, retrain_mapping
from forget_me.utils.hashing import sha256_file

# Sprint 1 approved these input hashes, not their use for Experiment 02 timing.
HISTORICAL = {
    "original_s0": (
        "original_P25_s0_rep_a_ea2e4948",
        "a5a542a0d71c063cca8c72c0bced30c75f21ced479c057bf9c4c45ea5dadce23",
    ),
    "retrain_P25_s0": (
        "retrain_P25_s0_retrain_bc17f8e3",
        "62dcfffa7c1d832a99d4fa249bf1a535b478a792961b881983934287ea322473",
    ),
}
# Only independently reviewed evidence digests may be added here. Each digest
# authenticates all four files through the evidence's files map.
APPROVED_EVIDENCE: dict[str, str] = {}


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _validate(folder: Path, job: dict, identity: dict, evidence: dict) -> dict:
    method, target = job["method"], job["target"]
    seed = identity["seed"]
    recipe = job["settings"]
    files = evidence["files"]
    for name in ("model.pt", "meta.json", "config.yaml", "val_metrics.json"):
        _require(sha256_file(folder / name) == files[name], f"{name} digest mismatch")
    config = yaml.safe_load((folder / "config.yaml").read_bytes())
    meta = json.loads((folder / "meta.json").read_bytes())
    metrics = json.loads((folder / "val_metrics.json").read_bytes())
    _require(evidence["recipe"] == recipe, "training recipe mismatch")
    expected = {
        "method": method,
        "target_public_id": target,
        "seed": seed,
        "limit": 0,
        "epochs": recipe["schedule"]["epochs"],
        "lr": recipe["optimizer"]["lr"],
        "weight_decay": recipe["optimizer"]["weight_decay"],
        "batch_size": recipe["loader"]["batch_size"],
        "num_workers": 0,
        "require_clean": True,
        "deterministic_mode": "strict",
    }
    _require(all(config.get(k) == v for k, v in expected.items()), "baseline config mismatch")
    classes = 62 if method == "original" else 61
    expected_meta = {
        "method": method,
        "target_public_id": target,
        "seed": seed,
        "num_classes": classes,
        "epochs": expected["epochs"],
        "status": "complete",
        "git_clean": True,
        "git_dirty": False,
        "commit_sha": identity["commit_sha"],
        "split_sha256": identity["split_sha256"],
        "output_checkpoint": files["model.pt"],
        "source_checkpoint": None,
        "device": "cuda",
    }
    _require(
        all(meta.get(k) == v for k, v in expected_meta.items()), "baseline provenance mismatch"
    )
    _require(evidence["environment"] == identity["environment"], "runtime mismatch")
    _require(meta["deterministic"]["mode"] == "strict", "determinism mismatch")
    _require(
        meta["deterministic"]["deterministic"]
        == identity["environment"]["determinism"]["deterministic"],
        "determinism flags mismatch",
    )
    _require(evidence["data_sha256"] == identity["config_hashes"]["data"], "data config mismatch")
    mapping = retrain_mapping(62, int(target[1:])) if target else {i: i for i in range(62)}
    _require(
        evidence["mapping"] == {str(k): v for k, v in mapping.items()}, "label mapping mismatch"
    )
    history = metrics["history"]
    _require(
        [row["epoch"] for row in history] == list(range(1, expected["epochs"] + 1)),
        "incomplete validation history",
    )
    _require(all(0 <= row["macro_f1"] <= 1 for row in history), "invalid validation scores")
    best = max(history, key=lambda row: row["macro_f1"])
    _require(
        metrics["best_epoch"] == best["epoch"] and metrics["val_macro_f1"] == best["macro_f1"],
        "best validation checkpoint mismatch",
    )
    timing = evidence["timing"]
    _require(timing["protocol"] == "synchronized_optimizer_steps_v1", "incomparable timing")
    compute, elapsed = timing["compute_seconds"], timing["elapsed_seconds"]
    _require(0 < compute <= elapsed and math.isfinite(elapsed), "invalid timing")
    _require(meta["compute_seconds"] == compute, "timing provenance mismatch")
    state = torch.load(folder / "model.pt", weights_only=True, map_location="cpu")
    build_model(classes, pretrained=False).load_state_dict(state, strict=True)
    _require(all(torch.isfinite(t).all().item() for t in state.values()), "non-finite checkpoint")
    return {
        "compute_seconds": compute,
        "elapsed_seconds": elapsed,
        "mask_seconds": 0.0,
        "source_commit": meta["commit_sha"],
        "best_epoch": best["epoch"],
    }


def audit(root: Path | None, name: str, job: dict, identity: dict) -> dict:
    """Return a portable decision. Failed or incomplete evidence schedules fresh work."""
    decision = {"reused": False, "reason": "no baseline root"}
    if root is None:
        return decision
    folder = root / name
    legacy, trusted = HISTORICAL.get(name, (None, None))
    if legacy and (root / legacy).exists():
        if folder.exists():
            return {**decision, "reason": "ambiguous candidate folders"}
        folder = root / legacy
    if not folder.is_dir():
        return {**decision, "reason": "no candidate"}
    decision["folder"] = folder.name
    try:
        checkpoint = sha256_file(folder / "model.pt")
        decision["checkpoint_sha256"] = checkpoint
        if trusted:
            _require(trusted == checkpoint, "historical checkpoint digest mismatch")
        evidence_path = folder / "matrix_evidence.json"
        if not evidence_path.is_file():
            return {**decision, "reason": "missing reviewed evidence and comparable compute timing"}
        digest = sha256_file(evidence_path)
        decision["evidence_sha256"] = digest
        _require(APPROVED_EVIDENCE.get(name) == digest, "unapproved evidence digest")
        evidence = json.loads(evidence_path.read_bytes())
        timing = _validate(folder, job, identity, evidence)
        return {**decision, "reused": True, "reason": "verified baseline", **timing}
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, yaml.YAMLError) as error:
        reason = (
            str(error)
            if type(error) is ValueError and len(str(error)) < 80
            else type(error).__name__
        )
        return {**decision, "reason": f"rejected: {reason}"}
