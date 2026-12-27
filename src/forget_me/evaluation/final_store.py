"""Private, digest-verified inference cache and single-pass test journal."""

import io
import math
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from forget_me.evaluation.final_inputs import checked_manifest, evaluation_campaign_id, safe_path
from forget_me.evaluation.final_metrics import Batch
from forget_me.unlearning.persistence import _write, json_bytes, verify
from forget_me.utils.hashing import canonical_json_bytes, sha256_file


def sample_ids(rows):
    return tuple(sha256(row["path"].encode()).hexdigest() for row in rows)


def cache_key(identity, checkpoint, partition, rows, head):
    return sha256(canonical_json_bytes({
        "checkpoint": checkpoint, "eval_commit": identity["eval_commit"],
        "eval_campaign_id": identity["eval_campaign_id"],
        "split": identity["split_sha256"], "partition": partition,
        "ids": sample_ids(rows), "head": head,
    })).hexdigest()


def _pack(batch):
    stream = io.BytesIO()
    np.savez(
        stream, ids=np.asarray(batch.ids), labels=batch.labels, features=batch.features,
        logits=batch.logits,
    )
    return stream.getvalue()


def _unpack(path, partition):
    with np.load(path, allow_pickle=False) as data:
        return Batch(
            partition, tuple(data["ids"].tolist()), data["labels"],
            data["logits"], data["features"],
        )


def _validate(batch, partition, rows, head):
    if (batch.partition != partition or batch.ids != sample_ids(rows)
            or not np.array_equal(batch.labels, [r["class_index"] for r in rows])
            or batch.logits.shape[1] != head):
        raise ValueError("Incorrect cache partition, order, class labels or head")


class EvaluationStore:
    """A fresh local mirror and one authoritative persistent seed journal."""

    def __init__(self, local: Path, persistent: Path, identity: dict, *, resume: bool):
        self.local = local.resolve()
        self.persistent = persistent.resolve()
        campaign_id = evaluation_campaign_id(self.persistent.parent)
        if (self.persistent.name != f"seed_{identity['seed']}"
                or identity.get("eval_campaign_id") != campaign_id):
            raise ValueError("Persistent seed path does not match evaluation campaign identity")
        if (self.local.is_relative_to(self.persistent)
                or self.persistent.is_relative_to(self.local)):
            raise ValueError("Evaluation roots must be disjoint")
        if self.local.exists():
            raise FileExistsError("Use a fresh local seed directory")
        path = self.persistent / "eval_manifest.json"
        if resume:
            if not path.is_file():
                raise ValueError("Missing evaluation journal. Preserve the directory for review.")
            self.manifest, _ = checked_manifest(safe_path(self.persistent, "eval_manifest.json"))
            if any(self.manifest.get(k) != v for k, v in identity.items()):
                raise ValueError("Incompatible evaluation provenance")
            if self.manifest.get("pending_test") is not None:
                raise RuntimeError("Ambiguous interrupted test pass. Stop for architecture review.")
            if self.manifest["status"] not in {"running", "complete"}:
                raise ValueError("Invalid evaluation status")
        else:
            if self.persistent.exists() and any(self.persistent.iterdir()):
                raise FileExistsError("Existing seed evidence requires verified resume")
            (self.persistent / "private").mkdir(parents=True)
            self.manifest = {
                **identity, "status": "running", "runs": [], "cache": {}, "pending_test": None,
            }
        self.local.mkdir(parents=True)
        if resume:
            self._restore()
        else:
            self.save_manifest()

    def _restore(self):
        manifest = self.manifest
        files = {}
        for key, record in manifest["cache"].items():
            if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
                raise ValueError("Invalid cache key")
            files[f"private/{key}.npz"] = record["sha256"]
            if not math.isfinite(record["seconds"]) or record["seconds"] < 0:
                raise ValueError("Invalid cache timing")
            if record["partition"] == "test":
                files[f"private/{key}.intent"] = sha256(key.encode()).hexdigest()
        seen = set()
        for run in manifest["runs"]:
            name = run["run_id"]
            path = f"runs/{name}/test_metrics.json"
            if name in seen or run["metrics_path"] != path or run["status"] != "complete":
                raise ValueError("Duplicate or invalid run record")
            seen.add(name)
            files[path] = run["metrics_sha256"]
        if "pooled_mia_sha256" in manifest:
            files["pooled_mia.json"] = manifest["pooled_mia_sha256"]
        if manifest["status"] == "complete" and "pooled_mia_sha256" not in manifest:
            raise ValueError("Incomplete pooled evidence")
        for directory in ("private", "runs"):
            for path in (self.persistent / directory).rglob("*"):
                if path.is_file() and path.relative_to(self.persistent).as_posix() not in files:
                    raise ValueError("Unregistered evidence. Preserve the seed for review.")
        if (self.persistent / "pooled_mia.json").exists() and "pooled_mia.json" not in files:
            raise ValueError("Unregistered pooled evidence. Preserve the seed for review.")
        for relative, digest in files.items():
            source = safe_path(self.persistent, relative)
            verify(source, digest)
            if _write(safe_path(self.local, relative), source) != digest:
                raise ValueError("Local restore checksum mismatch")
        source = self.persistent / "eval_manifest.json"
        if _write(self.local / source.name, source) != sha256_file(source):
            raise ValueError("Manifest restore checksum mismatch")

    def _publish(self, relative, data, *, replace=False):
        local = safe_path(self.local, relative)
        destination = safe_path(self.persistent, relative)
        digest = _write(local, data, replace=replace)
        if _write(destination, local, replace=replace) != digest:
            raise ValueError("Persistent read-back failed")
        return digest

    def save_manifest(self):
        digest = sha256(canonical_json_bytes(self.manifest)).hexdigest()
        self._publish(
            "eval_manifest.json", json_bytes({**self.manifest, "manifest_sha256": digest}),
            replace=True,
        )

    def cache(self, checkpoint_sha256, partition, rows, head, extract):
        """Commit the test intent before any test read. Never retry an ambiguous pass."""
        key = cache_key(self.manifest, checkpoint_sha256, partition, rows, head)
        relative = f"private/{key}.npz"
        records = self.manifest["cache"]
        if key in records:
            record = records[key]
            if record["partition"] != partition or record["checkpoint_sha256"] != checkpoint_sha256:
                raise ValueError("Cache provenance mismatch")
            path = self.local / relative
            verify(path, record["sha256"])
            batch = _unpack(path, partition)
            _validate(batch, partition, rows, head)
            return batch, record["seconds"]
        if self.manifest["status"] != "running":
            raise ValueError("Completed session is missing a cache entry")
        if self.manifest["pending_test"] is not None:
            raise RuntimeError("Unresolved test pass")
        if partition == "test":
            self.manifest["pending_test"] = key
            self.save_manifest()
            self._publish(f"private/{key}.intent", key.encode())
        started = perf_counter()
        batch = extract()
        seconds = perf_counter() - started
        _validate(batch, partition, rows, head)
        digest = self._publish(relative, _pack(batch))
        records[key] = {"sha256": digest, "seconds": seconds, "partition": partition,
                        "checkpoint_sha256": checkpoint_sha256}
        self.manifest["pending_test"] = None
        self.save_manifest()
        return batch, seconds

    def publish_run(self, payload):
        run_id = payload["run_id"]
        if self.manifest["status"] != "running" or self.manifest["pending_test"] or any(
            r["run_id"] == run_id for r in self.manifest["runs"]
        ):
            raise ValueError("Refusing to replace a completed evaluation")
        relative = f"runs/{run_id}/test_metrics.json"
        digest = self._publish(relative, json_bytes(payload))
        self.manifest["runs"].append({
            "run_id": run_id, "method": payload["method"],
            "checkpoint_sha256": payload["checkpoint_sha256"], "metrics_path": relative,
            "metrics_sha256": digest, "status": "complete",
        })
        self.save_manifest()

    def finish(self, pooled):
        if (self.manifest["status"] != "running" or self.manifest["pending_test"]
                or len(self.manifest["runs"]) != 21):
            raise ValueError("Expected 21 completed evaluation runs")
        self.manifest["pooled_mia_sha256"] = self._publish("pooled_mia.json", json_bytes(pooled))
        self.manifest["status"] = "complete"
        self.save_manifest()
