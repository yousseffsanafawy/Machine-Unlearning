"""Frozen final evaluator. Default behavior is a plan with no protected input access."""

import argparse
import io
import json
import os
import platform
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from forget_me.data.dataset import LFWDataset
from forget_me.evaluation.final_inputs import (
    CAMPAIGN,
    METHODS,
    PARTITIONS,
    TARGETS,
    TRAINING,
    evaluation_campaign_id,
    frozen_protocol,
    require_frozen,
    safe_path,
    staged_data,
    training_manifest,
)
from forget_me.evaluation.final_metrics import IDS, Batch, evaluate, fit, pooled_mia
from forget_me.evaluation.final_store import EvaluationStore, cache_key, sample_ids
from forget_me.models.resnet import build_model
from forget_me.runtime_dependencies import verify_runtime_dependencies
from forget_me.unlearning.persistence import verify
from forget_me.utils.config import PATHS
from forget_me.utils.reproducibility import configure_determinism


def runtime(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    packages = verify_runtime_dependencies(PATHS.root / "requirements-colab-l4.txt")
    if torch.cuda.is_initialized() or not torch.cuda.is_available():
        raise RuntimeError("Expected CUDA available before initialization")
    settings = configure_determinism(seed, mode="strict")
    if (settings["cuda_initialized_at_configure"]
            or not torch.are_deterministic_algorithms_enabled()
            or torch.is_deterministic_algorithms_warn_only_enabled()
            or not torch.backends.cudnn.deterministic or torch.backends.cudnn.benchmark):
        raise RuntimeError("Strict evaluation determinism required")
    if (torch.cuda.get_device_name() != "NVIDIA L4" or torch.version.cuda != "13.0"
            or torch.cuda.get_device_capability() != (8, 9)
            or any(not packages["versions"][k].endswith("+cu130")
                   for k in ("torch", "torchvision"))):
        raise RuntimeError("Expected the approved Colab L4 profile")
    return {
        "runtime_profile": "colab-l4", "versions": packages["versions"],
        "distribution_versions": packages["distribution_versions"],
        "base_versions": packages["base_versions"], "pins": packages["pins"],
        "platform": platform.platform(), "capability": list(torch.cuda.get_device_capability()),
        "python": platform.python_version(), "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "determinism": settings, "batch_size": 32, "num_workers": 0,
    }


class VerifiedImages(LFWDataset):
    """Hash the exact bytes decoded by the inherited deterministic transform."""

    def __getitem__(self, index):
        sample = self.samples[index]
        data = safe_path(PATHS.raw, sample["path"]).read_bytes()
        if sha256(data).hexdigest() != sample["sha256"]:
            raise ValueError("Image digest mismatch")
        with Image.open(io.BytesIO(data)) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, sample["class_index"], sha256(sample["path"].encode()).hexdigest()


def _load_model(checkpoint, digest, head):
    verify(checkpoint, digest)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = build_model(head, pretrained=False)
    model.load_state_dict(state, strict=True)
    if not all(torch.isfinite(value).all().item() for value in state.values()):
        raise ValueError("Non-finite checkpoint")
    return model.requires_grad_(False).eval().to("cuda")


@torch.inference_mode()
def _extract(model, partition, rows):
    dataset = VerifiedImages(
        {"samples": rows}, partition, train=False, allow_test=partition == "test"
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    labels, ids, logits, features = [], [], [], []
    pooled = []

    def capture(_module, _inputs, output):
        pooled.append(output.flatten(1).cpu().numpy())

    handle = model.avgpool.register_forward_hook(capture)
    try:
        for images, targets, names in loader:
            logits.append(model(images.to("cuda")).cpu().numpy())
            if len(pooled) != 1:
                raise ValueError("Expected a single average-pool output")
            features.append(pooled.pop())
            labels.append(targets.numpy())
            ids.extend(names)
        torch.cuda.synchronize()
    finally:
        handle.remove()
    return Batch(
        partition, tuple(ids), np.concatenate(labels),
        np.concatenate(logits), np.concatenate(features),
    )


def _run_inputs(store, directory, run, job, rows, *, test):
    head = 61 if job["method"] == "retrain" else 62
    digest = run["checkpoint_sha256"]
    model = None

    def extract():
        nonlocal model
        if model is None:
            model = _load_model(safe_path(directory, run["checkpoint"]), digest, head)
        return _extract(model, partition, rows[partition])

    batches, seconds = {}, 0.0
    for partition in (("test",) if test else PARTITIONS[:-1]):
        batch, duration = store.cache(digest, partition, rows[partition], head, extract)
        batches[partition] = batch
        seconds += duration
    return batches, seconds


def _target_rows(job):
    return (job["target"],) if job["target"] else TARGETS


def _distance(row, reference):
    """Absolute gaps from the paired Retrain for the exploratory attack."""
    gaps = {}
    for key in ("mia_roc_auc", "mia_balanced_accuracy", "mia_advantage"):
        if row[key] is None or reference[key] is None:
            gaps[key] = None
            row["unavailable_reasons"][f"mia_distance.{key}"] = "missing_paired_metric"
        else:
            gaps[key] = abs(row[key] - reference[key])
    return gaps


def _verify_runs(store, runs, jobs, rows):
    """Reject inconsistent completed entries before any further inference."""
    expected = {r["run_id"]: r for r in runs}
    keys = {}
    for run in runs:
        head = 61 if jobs[run["job"]]["method"] == "retrain" else 62
        for partition in PARTITIONS:
            key = cache_key(store.manifest, run["checkpoint_sha256"], partition,
                            rows[partition], head)
            keys[key] = (partition, run["checkpoint_sha256"])
    records = store.manifest["cache"]
    if not set(records) <= set(keys):
        raise ValueError("Unexpected cache identity")
    for key, record in records.items():
        if (record["partition"], record["checkpoint_sha256"]) != keys[key]:
            raise ValueError("Cache provenance mismatch")
    if store.manifest["runs"] and set(records) != set(keys):
        raise ValueError("Published metrics require all four cached partitions")
    existing = {}
    for entry in store.manifest["runs"]:
        run_id = entry["run_id"]
        run = expected[run_id]
        job = jobs[run["job"]]
        payload = json.loads((store.local / entry["metrics_path"]).read_bytes())
        for record in (entry, payload):
            if (record["method"] != job["method"]
                    or record["checkpoint_sha256"] != run["checkpoint_sha256"]
                    or record["run_id"] != run_id):
                raise ValueError("Incompatible evaluation run")
        if (payload["schema_version"] != 1 or payload["seed"] != store.manifest["seed"]
                or [row["target"] for row in payload["rows"]] != list(_target_rows(job))
                or any(row["partition"] != "test" for row in payload["rows"])):
            raise ValueError("Invalid evaluation coverage")
        for key in ("compute_seconds", "mask_seconds", "elapsed_seconds"):
            if payload["timing"][key] != run["timing"][key]:
                raise ValueError("Training time changed")
        existing[run_id] = payload
    if store.manifest["status"] == "complete" and set(existing) != set(expected):
        raise ValueError("Incomplete evaluation marked complete")
    return existing


def evaluate_seed(store, directory, manifest, rows):
    """Fit every target before opening the first holdout. Keep one pass per digest."""
    jobs = manifest["jobs"]
    runs = manifest["runs"]
    existing = _verify_runs(store, runs, jobs, rows)
    if store.manifest["status"] == "complete":
        return
    fitted, elapsed, tests = {}, {}, {}
    seen = set()
    for run in runs:
        job = jobs[run["job"]]
        run_id = run["run_id"]
        digest = run["checkpoint_sha256"]
        batches, seconds = _run_inputs(store, directory, run, job, rows, test=False)
        started = perf_counter()
        fitted[run_id] = {
            target: fit(batches["train"], batches["val"], batches["probe"], IDS.index(target))
            for target in _target_rows(job)
        }
        elapsed[run_id] = perf_counter() - started + (seconds if digest not in seen else 0)
        seen.add(digest)

    references = {}
    seen.clear()
    for run in runs:
        job = jobs[run["job"]]
        run_id = run["run_id"]
        digest = run["checkpoint_sha256"]
        batches, seconds = _run_inputs(store, directory, run, job, rows, test=True)
        tests[run_id] = batches["test"]
        if digest not in seen:
            elapsed[run_id] += seconds
        seen.add(digest)
        if job["method"] == "retrain":
            references[job["target"]] = run_id

    cohorts = {m: {} for m in METHODS}
    reference_rows = {}
    for run in sorted(runs, key=lambda r: jobs[r["job"]]["method"] != "retrain"):
        run_id = run["run_id"]
        job = jobs[run["job"]]
        method = job["method"]
        output = []
        started = perf_counter()
        for target, fitted_model in fitted[run_id].items():
            test = tests[run_id]
            reference = tests[references[target]]
            if run_id in existing:
                row = next(r for r in existing[run_id]["rows"] if r["target"] == target)
                scores = test.probabilities()[test.labels == IDS.index(target)].max(axis=1)
                pair = fitted_model.member_scores, scores
            else:
                row, pair = evaluate(fitted_model, test, reference)
            if method == "retrain":
                reference_rows[target] = row
            if run_id not in existing:
                row["diagnostics"]["mia"]["distance_from_retrain"] = _distance(
                    row, reference_rows[target]
                )
            cohorts[method][target] = (pair, row["diagnostics"]["mia"]["confusion"])
            output.append(row)
        if run_id not in existing:
            timing = {
                key: run["timing"][key]
                for key in ("compute_seconds", "mask_seconds", "elapsed_seconds")
            }
            timing["evaluation_seconds"] = elapsed[run_id] + perf_counter() - started
            store.publish_run({
                "schema_version": 1, "seed": manifest["seed"], "run_id": run_id,
                "method": method, "checkpoint_sha256": run["checkpoint_sha256"],
                "timing": timing, "rows": output,
            })

    if any(set(groups) != set(TARGETS) for groups in cohorts.values()):
        raise ValueError("Incomplete pooled membership groups")
    pooled = []
    for method in METHODS:
        pairs, decisions = zip(*(cohorts[method][t] for t in TARGETS), strict=True)
        pooled.append(pooled_mia(method, pairs, decisions))
    reference = next(row for row in pooled if row["method"] == "retrain")
    for row in pooled:
        row["distance_from_retrain"] = _distance(row, reference)
    store.finish({"schema_version": 1, "seed": manifest["seed"], "rows": pooled})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--training-commit", required=True)
    parser.add_argument("--eval-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--persist-root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    eval_campaign_id = evaluation_campaign_id(args.persist_root)
    if not args.execute:
        print(json.dumps({"status": "plan", "seed": args.seed, "campaign_id": CAMPAIGN,
                          "eval_campaign_id": eval_campaign_id,
                          "jobs": 21, "target_rows": 25}))
        return

    if Path(__file__).resolve() != PATHS.scripts / "evaluate_runs.py":
        raise RuntimeError("Runner and package must come from the same checkout")
    require_frozen(args.training_commit, args.eval_commit)
    roots = [p.resolve() for p in (args.campaign_root, args.out, args.persist_root)]
    if any(a.is_relative_to(b) for i, a in enumerate(roots) for j, b in enumerate(roots)
           if i != j):
        raise ValueError("Training, runtime and persistent roots must be separate")
    if any(p.is_relative_to(PATHS.data) or PATHS.data.is_relative_to(p) for p in roots[1:]):
        raise ValueError("Evaluation destinations must be separate from dataset staging")
    protocol = frozen_protocol()
    environment = runtime(args.seed)
    training, digest = training_manifest(roots[0], args.seed, protocol)
    if any(training["environment"][key] != environment[key] for key in (
        "runtime_profile", "versions", "pins", "gpu", "capability", "cuda", "cudnn",
    )):
        raise ValueError("Incompatible training runtime")
    rows = staged_data(training, protocol)
    identity = {
        "schema_version": 1, "campaign_id": CAMPAIGN, "seed": args.seed,
        "eval_campaign_id": eval_campaign_id,
        "training_commit": TRAINING, "eval_commit": args.eval_commit,
        "split_sha256": protocol["split_sha256"], "config_hashes": protocol["config_hashes"],
        "training_manifest_sha256": digest, "environment": environment,
        "sample_order_sha256": {
            partition: sha256(json.dumps(sample_ids(samples)).encode()).hexdigest()
            for partition, samples in rows.items()
        },
    }
    seed = f"seed_{args.seed}"
    store = EvaluationStore(
        safe_path(roots[1], seed), safe_path(roots[2], seed), identity, resume=args.resume
    )
    evaluate_seed(store, safe_path(roots[0], seed), training, rows)
    print(json.dumps({"status": store.manifest["status"], "seed": args.seed,
                      "eval_campaign_id": eval_campaign_id,
                      "runs": len(store.manifest["runs"])}))


if __name__ == "__main__":
    main()
