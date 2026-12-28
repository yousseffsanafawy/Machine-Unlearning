"""Read-only provenance checks for the immutable Experiment 02 campaign."""

import csv
import json
import math
import re
import subprocess
from collections import Counter
from hashlib import sha256
from pathlib import Path

import yaml

from forget_me.evaluation.final_metrics import IDS
from forget_me.final_reports import validate_eval_campaign_id
from forget_me.unlearning.data import make_random_labels
from forget_me.unlearning.persistence import json_bytes, verify
from forget_me.utils.config import PATHS
from forget_me.utils.hashing import canonical_json_bytes

TRAINING = "e99e993b4a5fec759bf3af3d65cc3c7362fd6aca"
CAMPAIGN = "exp02_e99e993_20261227_01"
TARGETS = ("P25", "P21", "P24", "P05", "P58")
METHODS = ("original", "retrain", "fine_tuning", "rl", "salun")
PARTITIONS = ("train", "val", "probe", "test")
NAME_MAP_HASH = "c675cd938be32e19895e54c92b6d76105815b4ac9b951b2aad8044d6fd01be17"
# Sprint 7 closure ledger. These identify the exact training manifest bytes by seed.
CLOSURE = (
    (73897, "9f9a6f9fedae8247fd08fef150dc35fe3884e355029961c7a6d7c8bd0a7de891"),
    (73251, "356277180e1dcd4033d2814c4f8ca0382e3fc765c393ae75643880e53445ae89"),
    (73152, "0cb6f1ba38a8b334a82101d755561dcd83070ea3416c4e6886bcd6281895e7a7"),
)


def evaluation_campaign_id(root: Path) -> str:
    """Require the canonical campaign directory itself, without aliasing or trimming."""
    name = root.name
    if validate_eval_campaign_id(name) != name or root.resolve().name != name:
        raise ValueError("Persistent evaluation root must use the exact campaign slug")
    return name


def git(*args):
    return subprocess.check_output(["git", *args], cwd=PATHS.root)


def require_frozen(training, evaluator):
    if training != TRAINING or not re.fullmatch("[0-9a-f]{40}", evaluator):
        raise ValueError("Incorrect training revision or evaluator SHA")
    head = git("rev-parse", "HEAD").decode().strip()
    tagged = git("rev-parse", "--verify", "refs/tags/eval-frozen^{commit}").decode().strip()
    if head != evaluator or tagged != evaluator or git("status", "--porcelain", "-uall"):
        raise RuntimeError("A clean checkout at the exact eval-frozen commit is required")
    # Reject an editable package imported from a different checkout.
    if not Path(__file__).resolve().is_relative_to(PATHS.src.resolve()):
        raise RuntimeError("Evaluator import is outside the reviewed checkout")


def _blob(path):
    return git("cat-file", "blob", f"{TRAINING}:{path}")


def frozen_protocol():
    """Read immutable source blobs even when the evaluator branch predates Gate 2."""
    files = {
        "targets": "data/splits/targets.json",
        "model": "configs/model/resnet18.yaml",
        "data": "configs/data/lfw.yaml",
        **{m: f"configs/unlearning/{m}.yaml" for m in METHODS[2:]},
    }
    content = {key: _blob(path) for key, path in files.items()}
    targets = json.loads(content["targets"])
    if targets["target_public_ids"] != list(TARGETS) or targets["split_seed"] != 42:
        raise ValueError("Unexpected targets or split seed")
    if git("diff", "--name-only", TRAINING, "HEAD", "--",
           "src/forget_me/data/dataset.py", "src/forget_me/models/resnet.py",
           "requirements-colab-l4.txt"):
        raise ValueError("Incompatible preprocessing, model or runtime profile")
    return {
        "config_hashes": {key: sha256(value).hexdigest() for key, value in content.items()},
        "settings": {k: yaml.safe_load(v) for k, v in content.items() if k != "targets"},
        "split_sha256": _blob("data/splits/splits.json.sha256").decode().split()[0],
        "manifest_input_sha256": _blob("data/manifests/images.csv.sha256").decode().split()[0],
        "name_map_sha256": NAME_MAP_HASH, "totals": targets["split_totals"],
    }


def expected_jobs(seed, settings):
    original = f"original_s{seed}"
    jobs = {original: {
        "method": "original", "target": None, "parent": None, "settings": settings["model"],
    }}
    for target in TARGETS:
        for method in METHODS[1:]:
            jobs[f"{method}_{target}_s{seed}"] = {
                "method": method, "target": target,
                "parent": None if method == "retrain" else original,
                "settings": settings["model" if method == "retrain" else method],
            }
    return jobs


def safe_path(root, relative):
    if not isinstance(relative, str) or "\\" in relative or ":" in relative:
        raise ValueError("Expected a portable relative path")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != relative:
        raise ValueError("Unsafe artifact path")
    result = root / path
    if result.resolve() != root.resolve() / path:
        raise ValueError("Symlink or escaping path")
    return result


def checked_manifest(path):
    raw = path.read_bytes()
    body = json.loads(raw)
    expected = body.pop("manifest_sha256", None)
    if sha256(canonical_json_bytes(body)).hexdigest() != expected:
        raise ValueError("Manifest checksum mismatch")
    return body, sha256(raw).hexdigest()


def training_manifest(root, seed, protocol):
    # Staging may rename the root. Bind by training revision and closure evidence.
    if seed not in (0, 1, 2):
        raise ValueError("Unexpected seed")
    directory = safe_path(root, f"seed_{seed}")
    path = safe_path(directory, "run_manifest.json")
    manifest, digest = checked_manifest(path)
    size, trusted_digest = CLOSURE[seed]
    if path.stat().st_size != size or digest != trusted_digest:
        raise ValueError("Training manifest differs from the closure record")
    expected = {
        "experiment": "02", "status": "complete", "seed": seed, "commit_sha": TRAINING,
        "targets": list(TARGETS), "jobs": expected_jobs(seed, protocol["settings"]),
        **{key: protocol[key] for key in (
            "split_sha256", "config_hashes", "manifest_input_sha256", "name_map_sha256"
        )},
    }
    if any(manifest.get(k) != v for k, v in expected.items()) or "previous_reports" in manifest:
        raise ValueError("Training provenance mismatch")
    runs = manifest["runs"]
    if len(runs) != 21 or {r["job"] for r in runs} != set(expected["jobs"]):
        raise ValueError("Incomplete or duplicate jobs")
    if [a for a in manifest["attempts"] if a["status"] == "complete"] != runs:
        raise ValueError("Inconsistent training attempts")
    if [e["run_id"] for e in manifest["events"] if e["event"] == "job_complete"] != [
        r["run_id"] for r in runs
    ]:
        raise ValueError("Inconsistent completion log")
    original = next(r for r in runs if r["job"] == f"original_s{seed}")
    for run in runs:
        job = expected["jobs"][run["job"]]
        attempt = run["attempt"]
        if type(attempt) is not int or attempt < 1:
            raise ValueError("Invalid attempt")
        directory_name = f"runs/{run['job']}/attempt_{attempt:04d}"
        if (run["status"] != "complete" or run["reused"] is not False
                or run["directory"] != directory_name
                or run["run_id"] != f"{run['job']}_a{attempt:04d}"
                or run["checkpoint"] != f"{directory_name}/model.pt"):
            raise ValueError("Unexpected training run identity")
        if job["parent"] and (
            run["parent_sha256"] != original["checkpoint_sha256"]
            or run["parent_checkpoint"] != original["checkpoint"]
        ):
            raise ValueError("Incorrect Original ancestry")
        if sha256(json_bytes(job)).hexdigest() != run["config_sha256"]:
            raise ValueError("Attempt configuration mismatch")
        timing = run["timing"]
        compute, mask, elapsed = (timing[k] for k in (
            "compute_seconds", "mask_seconds", "elapsed_seconds"
        ))
        if not (0 <= mask <= compute <= elapsed and math.isfinite(elapsed)):
            raise ValueError("Invalid training timing")
        if (job["method"] == "salun") != (mask > 0):
            raise ValueError("Mask timing mismatch")
        if job["method"] in METHODS[2:] and not math.isclose(
            compute, mask + timing["update_seconds"]
        ):
            raise ValueError("Incomplete update timing")
        checkpoint = safe_path(directory, run["checkpoint"])
        verify(checkpoint, run["checkpoint_sha256"])
        if not checkpoint.stat().st_size:
            raise ValueError("Empty checkpoint")
    return manifest, digest


def staged_data(manifest, protocol):
    """Validate metadata and label order before opening any image."""
    split = PATHS.splits / "splits.json"
    names = PATHS.splits / "name_map.json"
    images = PATHS.manifests / "images.csv"
    verify(split, protocol["split_sha256"])
    verify(names, protocol["name_map_sha256"])
    verify(images, protocol["manifest_input_sha256"])
    doc = json.loads(split.read_bytes())
    mapping = json.loads(names.read_bytes())
    classes = doc["classes"]
    if (doc["split_seed"] != 42 or set(doc["partitions"]) != set(PARTITIONS)
            or len(classes) != 62 or set(mapping) != set(IDS)):
        raise ValueError("Wrong frozen split metadata")
    for index, row in enumerate(classes):
        if row["public_id"] != IDS[index] or row["class_index"] != index or mapping[IDS[index]] != {
            "class_index": index, "identity": row["identity"]
        }:
            raise ValueError("Class map mismatch")
    with images.open(encoding="utf-8", newline="") as stream:
        inventory = {}
        for item in csv.DictReader(stream):
            key = item["relative_path"]
            if key in inventory:
                raise ValueError("Duplicate inventory record")
            inventory[key] = item
    seen, hashes = set(), set()
    rows = {name: [] for name in PARTITIONS}
    for sample in doc["samples"]:
        path = sample["path"]
        index = sample["class_index"]
        if type(index) is not int or index not in range(62) or IDS[index] != sample["public_id"]:
            raise ValueError("Invalid sample class")
        item = inventory[path]
        digest = item["sha256"]
        if (path in seen or digest in hashes or not re.fullmatch("[0-9a-f]{64}", digest)
                or item["identity"] != classes[index]["identity"]):
            raise ValueError("Duplicate sample or inventory mismatch")
        safe_path(PATHS.raw, path)
        seen.add(path)
        hashes.add(digest)
        rows[sample["partition"]].append({**sample, "sha256": digest})
    if {k: len(v) for k, v in rows.items()} != protocol["totals"]:
        raise ValueError("Partition size mismatch")
    for partition in rows.values():
        if {r["class_index"] for r in partition} != set(range(62)):
            raise ValueError("Missing partition class")
    if Counter(s["class_index"] for s in doc["samples"]) != {
        i: cls["n_images"] for i, cls in enumerate(classes)
    }:
        raise ValueError("Identity count mismatch")
    seed = manifest["seed"]
    labels = {}
    for target in TARGETS:
        index = IDS.index(target)
        paths = [r["path"] for r in rows["train"] if r["class_index"] == index]
        payload = {
            "seed": seed, "target": target,
            "sample_order_sha256": sha256(canonical_json_bytes(paths)).hexdigest(),
            "labels": make_random_labels(len(paths), index, seed).tolist(),
        }
        key = f"labels/{target}/random_labels.json"
        labels[key] = sha256(json_bytes(payload)).hexdigest()
    if labels != manifest["labels"]:
        raise ValueError("Shared random-label provenance mismatch")
    return rows
