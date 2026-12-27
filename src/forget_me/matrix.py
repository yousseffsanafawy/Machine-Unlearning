"""Experiment 02. One writer and one resumable registry per seed."""

import csv
import io
import json
import math
import shutil
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from forget_me.matrix_baselines import audit
from forget_me.training.train import RunConfig, execute_run
from forget_me.unlearning.data import make_random_labels
from forget_me.unlearning.methods import train_unlearned
from forget_me.unlearning.metrics import common_space_agreement
from forget_me.unlearning.persistence import Session, json_bytes, verify
from forget_me.unlearning.tuning import evaluate_checkpoint_with_splits
from forget_me.utils.config import PATHS, load_yaml
from forget_me.utils.hashing import canonical_json_bytes, sha256_file

METHODS = ("fine_tuning", "rl", "salun")
COLUMNS = (
    "seed",
    "target",
    "method",
    "n_retain",
    "n_forget",
    "macro_f1",
    "target_rate",
    "reject_rate",
    "other_share",
    "agreement",
    "compute_seconds",
    "mask_seconds",
    "elapsed_seconds",
    "reused",
    "run_id",
    "gpu",
    "new_compute_seconds",
    "new_elapsed_seconds",
)


def plan(seed: int) -> dict:
    """Read only public frozen settings. This path requires no dataset or CUDA."""
    files = {
        "targets": PATHS.splits / "targets.json",
        "data": PATHS.configs / "data/lfw.yaml",
        "model": PATHS.configs / "model/resnet18.yaml",
        **{method: PATHS.configs / "unlearning" / f"{method}.yaml" for method in METHODS},
    }
    targets = json.loads(files["targets"].read_bytes())["target_public_ids"]
    if targets != ["P25", "P21", "P24", "P05", "P58"] or seed not in (0, 1, 2):
        raise ValueError("Unexpected frozen targets or seed")
    model = load_yaml(files["model"])
    if (
        model["architecture"] != "resnet18"
        or model["head"] != {"original": 62, "retrained": 61}
        or model["checkpoint_rule"] != "best_validation_macro_f1"
        or model["schedule"] != {"epochs": 15, "scheduler": "cosine"}
        or model["optimizer"] != {"name": "adamw", "lr": 0.0001, "weight_decay": 0.0001}
        or model["loader"]["batch_size"] != 32
        or model["loader"]["num_workers"] != 0
        or model["pretrained"]["identifier"] != "IMAGENET1K_V1"
        or model["class_weights"]
        != {"rule": "proportional_to_inverse_train_count", "mean_weight": 1.0}
        or model["loss"] != "cross_entropy"
    ):
        raise ValueError("Unsupported baseline recipe")
    settings = {}
    for method, epochs in zip(METHODS, (5, 3, 3), strict=True):
        settings[method] = load_yaml(files[method])
        if settings[method] != {
            "method": method,
            "lr": 0.01,
            "epochs": epochs,
            "optimizer": "sgd",
            "momentum": 0.9,
            "weight_decay": 0.0,
            "batch_size": 32,
            "num_workers": 0,
            "random_labels": None if method == "fine_tuning" else "random_labels.json",
            "mask_density": 0.5 if method == "salun" else None,
        }:
            raise ValueError(f"Unsupported frozen configuration: {method}")
    original = f"original_s{seed}"
    jobs = {original: {"method": "original", "target": None, "settings": model, "parent": None}}
    for target in targets:
        jobs[f"retrain_{target}_s{seed}"] = {
            "method": "retrain",
            "target": target,
            "settings": model,
            "parent": None,
        }
        for method in METHODS:
            jobs[f"{method}_{target}_s{seed}"] = {
                "method": method,
                "target": target,
                "settings": settings[method],
                "parent": original,
            }
    return {
        "experiment": "02",
        "seed": seed,
        "targets": targets,
        "jobs": jobs,
        "config_hashes": {name: sha256_file(path) for name, path in files.items()},
        "split_sha256": (PATHS.splits / "splits.json.sha256").read_text().split()[0],
    }


def label_files(splits: dict, identity: dict) -> dict[str, bytes]:
    labels = {}
    for target in identity["targets"]:
        index = int(target[1:])
        paths = [
            row["path"]
            for row in splits["samples"]
            if row["partition"] == "train" and row["class_index"] == index
        ]
        if not paths or len(set(paths)) != len(paths):
            raise ValueError("Missing or duplicate target training samples")
        labels[f"labels/{target}/random_labels.json"] = json_bytes(
            {
                "target": target,
                "seed": identity["seed"],
                "sample_order_sha256": sha256(canonical_json_bytes(paths)).hexdigest(),
                "labels": make_random_labels(len(paths), index, identity["seed"]).tolist(),
            }
        )
    return labels


def _event(manifest: dict, event: str, **details) -> None:
    entry = {
        "utc": datetime.now(UTC).isoformat(),
        "seed": manifest["seed"],
        "event": event,
        **details,
    }
    manifest["events"].append(entry)
    print(json.dumps(entry), flush=True)


def _reports(manifest: dict, results: dict) -> tuple[bytes, bytes]:
    """One row per target and method, with Original timing deduplicated by run_id."""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    runs = {run["job"]: run for run in manifest["runs"]}
    seed = manifest["seed"]
    for target in manifest["targets"]:
        retrain = f"retrain_{target}_s{seed}"
        for method in ("original", "retrain", *METHODS):
            name = f"original_s{seed}" if method == "original" else f"{method}_{target}_s{seed}"
            if name not in runs:
                continue
            run = runs[name]
            metrics = results[name][target]
            agreement = None
            if method != "retrain" and retrain in results:
                agreement = common_space_agreement(
                    metrics["f_predictions"], results[retrain][target]["f_predictions"]
                )
            writer.writerow(
                {
                    "seed": seed,
                    "target": target,
                    "method": method,
                    "agreement": agreement,
                    "gpu": manifest["environment"]["gpu"],
                    "run_id": run["run_id"],
                    "reused": run["reused"],
                    **{key: value for key, value in run["timing"].items() if key in COLUMNS},
                    **{
                        key: metrics[key]
                        for key in (
                            "n_retain",
                            "n_forget",
                            "macro_f1",
                            "target_rate",
                            "reject_rate",
                            "other_share",
                        )
                    },
                }
            )
    events = b"".join(canonical_json_bytes(e) + b"\n" for e in manifest["events"])
    return stream.getvalue().encode(), events


def _snapshot(session: Session, manifest: dict, results: dict) -> None:
    summary, events = _reports(manifest, results)
    # The manifest is authoritative. A disconnect between report writes can
    # leave either the previous or the next verified report on disk.
    manifest["previous_reports"] = {
        key: manifest.get(key) for key in ("validation_summary_sha256", "events_sha256")
    }
    manifest["validation_summary_sha256"] = sha256(summary).hexdigest()
    manifest["events_sha256"] = sha256(events).hexdigest()
    session.save_manifest(manifest)
    session.save("reports/validation_summary.csv", summary, replace=True)
    session.save("reports/events.jsonl", events, replace=True)
    manifest.pop("previous_reports")
    session.save_manifest(manifest)


def _metrics(path: Path, splits: dict, target: str, retrain: bool) -> dict:
    metrics = evaluate_checkpoint_with_splits(
        path, splits, target_index=int(target[1:]), retrain=retrain, device="cuda"
    )
    result = {
        key: float(metrics[key])
        for key in ("macro_f1", "target_rate", "reject_rate", "other_share", "threshold")
    }
    if not all(0 <= value <= 1 for value in result.values()) or not math.isclose(
        sum(result[key] for key in ("target_rate", "reject_rate", "other_share")), 1.0
    ):
        raise ValueError("Invalid validation metrics")
    result["n_retain"] = len(metrics["r_targets"])
    result["n_forget"] = len(metrics["f_targets"])
    result["f_predictions"] = metrics["f_predictions"].tolist()
    if (
        not result["n_retain"]
        or result["n_forget"] != len(result["f_predictions"])
        or not result["n_forget"]
    ):
        raise ValueError("Invalid validation counts")
    return result


def _record_model(session: Session, run: dict, source: Path, expected: str) -> Path:
    relative = f"{run['directory']}/model.pt"
    local = session.local / relative
    verify(source, expected)
    if local != source:
        local.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as original, local.open("xb") as output:
            shutil.copyfileobj(original, output)
        verify(local, expected)
    session.publish(relative, expected)
    run["checkpoint"] = relative
    run["checkpoint_sha256"] = expected
    return local


def _produce(session: Session, manifest: dict, run: dict, splits: dict, root: Path | None) -> Path:
    name = run["job"]
    job = manifest["jobs"][name]
    method, target, settings = job["method"], job["target"], job["settings"]
    directory = session.local / run["directory"]
    seed = manifest["seed"]
    started = perf_counter()
    if job["parent"]:
        parent = session.local / run["parent_checkpoint"]
        verify(parent, run["parent_sha256"])
        original = torch.load(parent, weights_only=True, map_location="cpu")
        labels = None
        if settings["random_labels"]:
            label_path = f"labels/{target}/random_labels.json"
            verify(session.local / label_path, manifest["labels"][label_path])
            labels = np.asarray(json.loads((session.local / label_path).read_bytes())["labels"])

        def checkpoint(epoch, path, timing):
            if epoch != settings["epochs"] or "checkpoint" in run:
                raise ValueError("Unexpected checkpoint")
            _record_model(session, run, path, sha256_file(path))
            run["timing"] = timing

        train_unlearned(
            method=method,
            original_state=original,
            splits=splits,
            target_index=int(target[1:]),
            seed=seed,
            lr=settings["lr"],
            epochs=settings["epochs"],
            checkpoint_epochs=[settings["epochs"]],
            out_dir=directory / "checkpoints",
            batch_size=settings["batch_size"],
            num_workers=settings["num_workers"],
            random_labels=labels,
            device="cuda",
            on_checkpoint=checkpoint,
        )
        if "checkpoint" not in run:
            raise ValueError("Missing final checkpoint")
    elif run["reused"]:
        decision = manifest["baseline_audit"][name]
        _record_model(
            session, run, root / decision["folder"] / "model.pt", decision["checkpoint_sha256"]
        )
        run["timing"] = {key: decision[key] for key in ("compute_seconds", "mask_seconds")}
        run["best_epoch"] = decision["best_epoch"]
    else:
        config = RunConfig(
            method=method,
            target_public_id=target,
            seed=seed,
            epochs=settings["schedule"]["epochs"],
            lr=settings["optimizer"]["lr"],
            weight_decay=settings["optimizer"]["weight_decay"],
            batch_size=settings["loader"]["batch_size"],
            num_workers=settings["loader"]["num_workers"],
            out_root=directory / "baseline",
            require_clean=True,
            deterministic_mode="strict",
        )
        output = execute_run(config, measure_compute=True)
        meta = json.loads((output / "meta.json").read_bytes())
        if (
            meta["commit_sha"] != manifest["commit_sha"]
            or meta["split_sha256"] != manifest["split_sha256"]
        ):
            raise ValueError("Baseline source changed during execution")
        _record_model(session, run, output / "model.pt", meta["output_checkpoint"])
        history = (output / "val_metrics.json").read_bytes()
        run["history_sha256"] = session.save(f"{run['directory']}/val_metrics.json", history)
        run["best_epoch"] = json.loads(history)["best_epoch"]
        run["timing"] = {"compute_seconds": meta["compute_seconds"], "mask_seconds": 0.0}
    timing = run["timing"]
    elapsed = perf_counter() - started
    timing["elapsed_seconds"] = (
        manifest["baseline_audit"][name]["elapsed_seconds"] if run["reused"] else elapsed
    )
    timing["new_compute_seconds"] = 0.0 if run["reused"] else timing["compute_seconds"]
    timing["new_elapsed_seconds"] = 0.0 if run["reused"] else elapsed
    run["preparation_seconds"] = elapsed if run["reused"] else 0.0
    if not (
        0 <= timing["mask_seconds"] <= timing["compute_seconds"] <= timing["elapsed_seconds"]
        and math.isfinite(timing["elapsed_seconds"])
    ):
        raise ValueError("Invalid compute timing")
    return session.local / run["checkpoint"]


def _parent(job: dict, complete: dict) -> dict:
    if not job["parent"]:
        return {}
    parent = complete[job["parent"]]
    return {"parent_checkpoint": parent["checkpoint"], "parent_sha256": parent["checkpoint_sha256"]}


def _restore(session: Session, manifest: dict) -> dict:
    results = {}
    complete = {}
    registered = set()
    for attempt in manifest["attempts"]:
        name = attempt["job"]
        job = manifest["jobs"][name]
        if name in complete:
            raise ValueError("Duplicate completed job")
        directory = f"runs/{name}/attempt_{attempt['attempt']:04d}"
        if attempt["directory"] != directory:
            raise ValueError("Invalid attempt path")
        if attempt["run_id"] != f"{name}_a{attempt['attempt']:04d}":
            raise ValueError("Invalid attempt ID")
        if directory in registered:
            raise ValueError("Duplicate attempt directory")
        registered.add(directory)
        if any(attempt.get(k) != v for k, v in _parent(job, complete).items()):
            raise ValueError("Incompatible parent checkpoint")
        config = session.restore(f"{directory}/config.json", attempt["config_sha256"])
        if json.loads(config.read_bytes()) != job:
            raise ValueError("Incompatible job config")
        if "checkpoint" in attempt:
            if attempt["checkpoint"] != f"{directory}/model.pt":
                raise ValueError("Invalid checkpoint path")
            session.restore(attempt["checkpoint"], attempt["checkpoint_sha256"])
        if "history_sha256" in attempt:
            session.restore(f"{directory}/val_metrics.json", attempt["history_sha256"])
        if attempt["status"] != "complete":
            if attempt["status"] not in {"running", "interrupted", "failed"}:
                raise ValueError("Invalid attempt status")
            continue
        if "checkpoint" not in attempt:
            raise ValueError("Completed attempt missing checkpoint")
        saved = session.restore(f"{directory}/validation.json", attempt["validation_sha256"])
        results[name] = json.loads(saved.read_bytes())
        expected = {job["target"]} if job["target"] else set(manifest["targets"])
        if set(results[name]) != expected:
            raise ValueError("Incomplete target validation")
        complete[name] = attempt
    if list(complete.values()) != manifest["runs"]:
        raise ValueError("Inconsistent completed registry")
    finished = [event["run_id"] for event in manifest["events"] if event["event"] == "job_complete"]
    if finished != [run["run_id"] for run in manifest["runs"]]:
        raise ValueError("Completed registry disagrees with job completion events")
    for path in (session.persistent / "runs").glob("*/attempt_*/validation.json"):
        if path.parent.relative_to(session.persistent).as_posix() not in registered:
            raise ValueError("Unregistered validation evidence. Preserve the session for review.")
    summary, events = _reports(manifest, results)
    if (
        sha256(summary).hexdigest() != manifest["validation_summary_sha256"]
        or sha256(events).hexdigest() != manifest["events_sha256"]
    ):
        raise ValueError("Registry disagrees with the saved reports")
    return results


def run_seed(
    identity: dict,
    splits: dict,
    local: Path,
    persistent: Path,
    *,
    baseline_root: Path | None = None,
    resume: bool = False,
) -> dict:
    """Run or recover one seed after strict CLI preflight."""
    if (
        persistent.is_dir()
        and any(persistent.iterdir())
        and not (persistent / "run_manifest.json").is_file()
    ):
        raise ValueError(
            "Uninitialized seed directory without run_manifest.json. Preserve it for review "
            "and start in a fresh campaign with fresh local and persistent paths."
        )
    if baseline_root and any(
        path.resolve().is_relative_to(baseline_root.resolve())
        or baseline_root.resolve().is_relative_to(path.resolve())
        for path in (local, persistent)
    ):
        raise ValueError("Baseline inputs must be disjoint from output directories")
    labels = label_files(splits, identity)
    identity = {
        **identity,
        "labels": {path: sha256(payload).hexdigest() for path, payload in labels.items()},
    }
    identity["baseline_audit"] = {
        name: audit(baseline_root, name, job, identity)
        for name, job in identity["jobs"].items()
        if not job["parent"]
    }
    session = Session(local, persistent, resume=resume)
    if resume:
        manifest = session.load_manifest()
        if any(manifest.get(k) != v for k, v in identity.items()):
            raise ValueError("Incompatible session inputs, configuration or runtime")
        for path, digest in identity["labels"].items():
            session.restore(path, digest)
        results = _restore(session, manifest)
        previous = manifest.get("previous_reports")
        for filename, key in (
            ("validation_summary.csv", "validation_summary_sha256"),
            ("events.jsonl", "events_sha256"),
        ):
            relative = f"reports/{filename}"
            if previous is None:
                session.restore(relative, manifest[key])
            else:
                path = session.persistent / relative
                digest = sha256_file(path) if path.is_file() else None
                if digest not in (manifest[key], previous[key]):
                    raise ValueError(f"Corrupt report: {filename}")
        if previous is not None:
            manifest.pop("previous_reports")
            _snapshot(session, manifest, results)
        if manifest["status"] == "complete":
            if set(results) != set(identity["jobs"]):
                raise ValueError("Incomplete registry marked complete")
            if previous is None:
                session.restore(
                    "run_manifest.json", sha256_file(session.persistent / "run_manifest.json")
                )
            return manifest
        for attempt in manifest["attempts"]:
            if attempt["status"] == "running":
                attempt["status"] = "interrupted"
                _event(manifest, "interrupted", run_id=attempt["run_id"])
    else:
        manifest = {**identity, "runs": [], "attempts": [], "events": [], "status": "preparing"}
        results = {}
        for path, payload in labels.items():
            session.save(path, payload)
        for name, decision in identity["baseline_audit"].items():
            _event(manifest, "baseline_audit", job=name, **decision)

    manifest["status"] = "running"
    _event(manifest, "resumed" if resume else "started")
    _snapshot(session, manifest, results)
    complete = {run["job"]: run for run in manifest["runs"]}
    for name, job in identity["jobs"].items():
        if name in complete:
            continue
        number = 1
        while (session.persistent / f"runs/{name}/attempt_{number:04d}").exists():
            number += 1
        directory = f"runs/{name}/attempt_{number:04d}"
        (session.persistent / directory).mkdir(parents=True)
        run = {
            "job": name,
            "run_id": f"{name}_a{number:04d}",
            "directory": directory,
            "attempt": number,
            "status": "running",
            "reused": identity["baseline_audit"].get(name, {}).get("reused", False),
            "config_sha256": session.save(f"{directory}/config.json", json_bytes(job)),
            **_parent(job, complete),
        }
        manifest["attempts"].append(run)
        _event(manifest, "job_started", run_id=run["run_id"])
        _snapshot(session, manifest, results)
        try:
            path = _produce(session, manifest, run, splits, baseline_root)
            targets = [job["target"]] if job["target"] else identity["targets"]
            rows = {t: _metrics(path, splits, t, job["method"] == "retrain") for t in targets}
            run["validation_sha256"] = session.save(
                f"{directory}/validation.json", json_bytes(rows)
            )
            verify(session.persistent / directory / "config.json", run["config_sha256"])
            if "history_sha256" in run:
                verify(session.persistent / directory / "val_metrics.json", run["history_sha256"])
            verify(session.persistent / run["checkpoint"], run["checkpoint_sha256"])
            verify(session.persistent / f"{directory}/validation.json", run["validation_sha256"])
        except BaseException as error:
            run["status"] = "failed"
            manifest["status"] = "interrupted"
            _event(manifest, "job_failed", run_id=run["run_id"], error=type(error).__name__)
            _snapshot(session, manifest, results)
            raise
        run["status"] = "complete"
        results[name] = rows
        complete[name] = run
        manifest["runs"].append(run)
        _event(manifest, "job_complete", run_id=run["run_id"], timing=run["timing"])
        _snapshot(session, manifest, results)
    manifest["status"] = "complete"
    _event(manifest, "complete", jobs=len(complete))
    _snapshot(session, manifest, results)
    return manifest
