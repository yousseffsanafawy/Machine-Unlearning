"""File-backed synthetic integration. No real data, model weights or devices are needed."""

import csv
import json
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from forget_me.evaluation import final_inputs as inputs
from forget_me.evaluation.final_metrics import Batch
from forget_me.evaluation.final_store import EvaluationStore, cache_key, sample_ids
from forget_me.unlearning.persistence import json_bytes
from forget_me.utils.hashing import canonical_json_bytes, sha256_file

EVAL = "a" * 40
EVAL_CAMPAIGN = "evaluation"


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import evaluate_runs

    return evaluate_runs


def make_manifest(seed):
    settings = {name: {"fixture": name} for name in ("model", *inputs.METHODS[2:])}
    protocol = {
        "settings": settings, "split_sha256": "b" * 64, "name_map_sha256": "c" * 64,
        "manifest_input_sha256": "d" * 64,
        "config_hashes": {k: "e" * 64 for k in ("model", "targets", "data", *inputs.METHODS[2:])},
    }
    jobs = inputs.expected_jobs(seed, settings)
    runs = []
    for name, job in jobs.items():
        directory = f"runs/{name}/attempt_0001"
        mask = 0.25 if job["method"] == "salun" else 0.0
        run = {
            "job": name, "run_id": f"{name}_a0001", "attempt": 1, "directory": directory,
            "status": "complete", "reused": False, "checkpoint": f"{directory}/model.pt",
            "checkpoint_sha256": sha256(name.encode()).hexdigest(),
            "config_sha256": sha256(json_bytes(job)).hexdigest(),
            "timing": {"compute_seconds": 2, "elapsed_seconds": 3,
                       "mask_seconds": mask, "update_seconds": 2 - mask},
        }
        if job["parent"]:
            run.update(parent_checkpoint=runs[0]["checkpoint"],
                       parent_sha256=runs[0]["checkpoint_sha256"])
        runs.append(run)
    manifest = {
        **{k: v for k, v in protocol.items() if k != "settings"},
        "seed": seed, "commit_sha": inputs.TRAINING, "experiment": "02", "status": "complete",
        "targets": list(inputs.TARGETS), "jobs": jobs, "runs": runs, "attempts": runs,
        "events": [{"event": "job_complete", "run_id": r["run_id"]} for r in runs],
    }
    return protocol, manifest


def identity(seed=0):
    protocol, training = make_manifest(seed)
    digest = sha256(canonical_json_bytes(training)).hexdigest()
    return {
        "schema_version": 1, "seed": seed, "training_commit": inputs.TRAINING,
        "eval_commit": EVAL, "campaign_id": inputs.CAMPAIGN, "split_sha256": "b" * 64,
        "eval_campaign_id": EVAL_CAMPAIGN,
        "config_hashes": protocol["config_hashes"],
        "training_manifest_sha256": sha256(
            json_bytes({**training, "manifest_sha256": digest})
        ).hexdigest(),
        "environment": {"runtime_profile": "synthetic"},
        "sample_order_sha256": {
            p: sha256(json.dumps(sample_ids(samples)).encode()).hexdigest()
            for p, samples in make_rows().items()
        },
    }


def save_manifest(path, body):
    digest = sha256(canonical_json_bytes(body)).hexdigest()
    path.write_bytes(json_bytes({**body, "manifest_sha256": digest}))


def test_default_and_gate_before_protected_inputs(cli, monkeypatch, tmp_path, capsys):
    args = [
        "evaluate_runs.py", "--seed", "0", "--campaign-root", str(tmp_path / "in"),
        "--out", str(tmp_path / "out"), "--persist-root", str(tmp_path / "durable"),
        "--training-commit", inputs.TRAINING, "--eval-commit", EVAL,
    ]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(cli, "training_manifest", lambda *a: pytest.fail("protected input"))
    monkeypatch.setattr(inputs, "git", lambda *a: pytest.fail("unexpected preflight"))
    cli.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "plan"
    assert plan["campaign_id"] == inputs.CAMPAIGN and plan["eval_campaign_id"] == "durable"
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(sys, "argv", [*args, "--execute"])
    monkeypatch.setattr(inputs, "git", lambda *a: b"b" * 40)
    with pytest.raises(RuntimeError, match="eval-frozen"):
        cli.main()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["A09", "a.b_c-1", "x" * 64])
def test_campaign_slug_matches_reporter(tmp_path, name):
    from forget_me.final_reports import validate_eval_campaign_id

    assert inputs.evaluation_campaign_id(tmp_path / name) == validate_eval_campaign_id(name)


@pytest.mark.parametrize("name", [
    "ab", "a" * 65, "a..b", "_bad", "a b", "a\\b", "default", "TBD", "unassigned",
    "placeholder", "final_eval_unassigned", "todo", "changeme", "éval",
])
def test_invalid_campaign_slug_rejected_by_both_components(tmp_path, name):
    from forget_me.final_reports import validate_eval_campaign_id

    with pytest.raises(ValueError):
        validate_eval_campaign_id(name)
    with pytest.raises(ValueError):
        inputs.evaluation_campaign_id(tmp_path / name)


def test_campaign_path_must_match_exact_slug(tmp_path):
    with pytest.raises(ValueError, match="exact campaign slug"):
        inputs.evaluation_campaign_id(tmp_path / " evaluation")


def test_renamed_campaign_cannot_resume(tmp_path):
    root = tmp_path / EVAL_CAMPAIGN
    EvaluationStore(tmp_path / "first", root / "seed_0", identity(), resume=False)
    renamed = root.rename(tmp_path / "different")
    seed = renamed / "seed_0"
    before = (seed / "eval_manifest.json").read_bytes()
    with pytest.raises(ValueError, match="campaign identity"):
        EvaluationStore(tmp_path / "second", seed, identity(), resume=True)
    with pytest.raises(ValueError, match="provenance"):
        EvaluationStore(
            tmp_path / "third", seed, {**identity(), "eval_campaign_id": renamed.name},
            resume=True,
        )
    assert (seed / "eval_manifest.json").read_bytes() == before
    assert not (tmp_path / "third").exists()


@pytest.mark.parametrize("dirty, tag", [(True, EVAL), (False, "b" * 40)])
def test_dirty_or_mismatched_tag(monkeypatch, dirty, tag):
    def git(*args):
        if args[0] == "status":
            return b" M file" if dirty else b""
        return (EVAL if args[-1] == "HEAD" else tag).encode()

    monkeypatch.setattr(inputs, "git", git)
    with pytest.raises(RuntimeError, match="eval-frozen"):
        inputs.require_frozen(inputs.TRAINING, EVAL)
    with pytest.raises(ValueError, match="training revision"):
        inputs.require_frozen("b" * 40, EVAL)


@pytest.mark.parametrize(("seed", "digest"), [
    (0, "9f9a6f9fedae8247fd08fef150dc35fe3884e355029961c7a6d7c8bd0a7de891"),
    (1, "356277180e1dcd4033d2814c4f8ca0382e3fc765c393ae75643880e53445ae89"),
    (2, "0cb6f1ba38a8b334a82101d755561dcd83070ea3416c4e6886bcd6281895e7a7"),
])
def test_full_seed_ledger_digest_required(tmp_path, monkeypatch, seed, digest):
    assert inputs.CLOSURE[seed][1] == digest
    protocol, manifest = make_manifest(seed)
    directory = tmp_path / f"seed_{seed}"
    directory.mkdir()
    path = directory / "run_manifest.json"
    save_manifest(path, manifest)
    observed = sha256_file(path)
    # A valid canonical body and matching length cannot excuse a changed final hex digit.
    different = observed[:-1] + ("1" if observed[-1] == "0" else "0")
    ledger = list(inputs.CLOSURE)
    ledger[seed] = (path.stat().st_size, different)
    monkeypatch.setattr(inputs, "CLOSURE", ledger)
    monkeypatch.setattr(inputs, "verify", lambda *a: pytest.fail("checkpoint access"))
    with pytest.raises(ValueError, match="closure record"):
        inputs.training_manifest(tmp_path, seed, protocol)


@pytest.mark.parametrize("damage", ["none", "parent", "config", "checkpoint", "escape", "manifest"])
def test_training_manifest_provenance(tmp_path, monkeypatch, damage):
    protocol, manifest = make_manifest(0)
    seed = tmp_path / "seed_0"
    seed.mkdir()
    for run in manifest["runs"]:
        path = seed / run["checkpoint"]
        path.parent.mkdir(parents=True)
        path.write_bytes(run["job"].encode())
    if damage == "parent":
        manifest["runs"][2]["parent_sha256"] = "0" * 64
    if damage == "config":
        manifest["runs"][2]["config_sha256"] = "0" * 64
    if damage == "checkpoint":
        (seed / manifest["runs"][0]["checkpoint"]).write_bytes(b"damaged")
    if damage == "escape":
        manifest["runs"][0]["checkpoint"] = "../model.pt"
    path = seed / "run_manifest.json"
    save_manifest(path, manifest)
    if damage == "manifest":
        path.write_bytes(path.read_bytes().replace(b'"02"', b'"01"'))
    monkeypatch.setattr(inputs, "CLOSURE", [(path.stat().st_size, sha256_file(path))])
    if damage == "none":
        verified, digest = inputs.training_manifest(tmp_path, 0, protocol)
        assert len(verified["runs"]) == 21 and digest == sha256_file(path)
    else:
        with pytest.raises(ValueError):
            inputs.training_manifest(tmp_path, 0, protocol)


def make_rows():
    return {
        partition: [
            {"path": f"fixture/{partition}/{i}", "class_index": i} for i in range(62)
        ] for partition in inputs.PARTITIONS
    }


@pytest.mark.parametrize("damage", ["none", "map", "duplicate", "labels", "split"])
def test_staged_metadata_without_images(tmp_path, monkeypatch, damage):
    monkeypatch.setattr(inputs, "PATHS", SimpleNamespace(
        splits=tmp_path, manifests=tmp_path, raw=tmp_path / "absent",
    ))
    names = {
        pid: {"class_index": i, "identity": f"fixture_{i}"}
        for i, pid in enumerate(inputs.IDS)
    }
    classes = [
        {"public_id": pid, "n_images": 4, **entry} for pid, entry in names.items()
    ]
    if damage == "map":
        names["P25"]["class_index"] = 26
    rows = make_rows()
    samples = [
        {**row, "partition": partition, "public_id": inputs.IDS[row["class_index"]]}
        for partition, group in rows.items() for row in group
    ]
    inventory = ["relative_path,identity,sha256"]
    for sample in samples:
        path = sample["path"]
        digest = sha256(path.encode()).hexdigest()
        inventory.append(f"{path},fixture_{sample['class_index']},{digest}")
    if damage == "duplicate":
        samples[-1]["path"] = samples[61]["path"]
    split = tmp_path / "splits.json"
    split.write_bytes(json_bytes({
        "split_seed": 42, "partitions": list(inputs.PARTITIONS),
        "classes": classes, "samples": samples,
    }))
    mapping = tmp_path / "name_map.json"
    mapping.write_bytes(json_bytes(names))
    images = tmp_path / "images.csv"
    images.write_text("\n".join(inventory), encoding="utf-8")
    protocol = {
        "split_sha256": sha256_file(split), "name_map_sha256": sha256_file(mapping),
        "manifest_input_sha256": sha256_file(images), "totals": dict.fromkeys(rows, 62),
    }
    labels = {}
    for target in inputs.TARGETS:
        index = inputs.IDS.index(target)
        payload = {
            "seed": 0, "target": target,
            "sample_order_sha256": sha256(
                canonical_json_bytes([rows["train"][index]["path"]])
            ).hexdigest(),
            "labels": inputs.make_random_labels(1, index, 0).tolist(),
        }
        labels[f"labels/{target}/random_labels.json"] = sha256(json_bytes(payload)).hexdigest()
    if damage == "labels":
        labels.clear()
    if damage == "split":
        split.write_bytes(b"tampered")
    manifest = {"seed": 0, "labels": labels}
    if damage == "none":
        staged = inputs.staged_data(manifest, protocol)
        assert [r["path"] for r in staged["test"]] == [r["path"] for r in rows["test"]]
    else:
        with pytest.raises(ValueError):
            inputs.staged_data(manifest, protocol)
    assert not inputs.PATHS.raw.exists()


def synthetic_batch(partition, rows, head):
    labels = np.array([row["class_index"] for row in rows])
    logits = np.zeros((len(labels), head))
    features = np.zeros((len(labels), 512))
    features[:, :62] = np.eye(62)[labels]
    return Batch(partition, sample_ids(rows), labels, logits, features)


def test_ambiguous_test_pass_blocks_resume(tmp_path):
    root = tmp_path / EVAL_CAMPAIGN / "seed_0"
    store = EvaluationStore(tmp_path / "local", root, identity(), resume=False)
    rows = make_rows()["test"]

    def disconnect():
        raise ConnectionError("interrupted test")

    with pytest.raises(ConnectionError):
        store.cache("d" * 64, "test", rows, 62, disconnect)
    before = (root / "eval_manifest.json").read_bytes()
    with pytest.raises(RuntimeError, match="architecture review"):
        EvaluationStore(tmp_path / "resume", root, identity(), resume=True)
    with pytest.raises(FileExistsError):
        EvaluationStore(tmp_path / "fresh", root, identity(), resume=False)
    assert (root / "eval_manifest.json").read_bytes() == before


@pytest.mark.parametrize("damage", ["cache", "manifest", "orphan", "revision", "order"])
def test_cache_integrity_and_resume(tmp_path, damage):
    root = tmp_path / EVAL_CAMPAIGN / "seed_0"
    rows = make_rows()["test"]
    expected = identity()
    store = EvaluationStore(tmp_path / "local", root, expected, resume=False)
    assert cache_key(expected, "d" * 64, "test", rows, 62) != cache_key(
        {**expected, "eval_campaign_id": "elsewhere"}, "d" * 64, "test", rows, 62
    )
    store.cache("d" * 64, "test", rows, 62, lambda: synthetic_batch("test", rows, 62))
    if damage == "cache":
        next((root / "private").glob("*.npz")).write_bytes(b"invalid")
    elif damage == "manifest":
        (root / "eval_manifest.json").write_bytes(b"{}")
    elif damage == "orphan":
        (root / "private" / "orphan.npz").write_bytes(b"invalid")
    elif damage == "revision":
        expected["eval_commit"] = "f" * 40
    else:
        # Restore the original journal with a different order binding.
        reversed_ids = sample_ids(rows[::-1])
        expected["sample_order_sha256"]["test"] = sha256(
            json.dumps(reversed_ids).encode()
        ).hexdigest()
        assert cache_key(expected, "d" * 64, "test", rows, 62) != cache_key(
            expected, "d" * 64, "test", rows[::-1], 62
        )
    with pytest.raises(ValueError):
        EvaluationStore(tmp_path / "resume", root, expected, resume=True)


def test_campaign_handoff_and_single_pass_recovery(cli, tmp_path, monkeypatch):
    from forget_me.final_reports import audit_final_evaluation, build_final_report

    campaign = tmp_path / EVAL_CAMPAIGN
    rows = make_rows()
    passes = []
    methods = {}
    monkeypatch.setattr(cli, "_load_model", lambda path, digest, head: (digest, head))

    def extract(model, partition, samples):
        if partition == "test":
            assert all((model[0], p) in passes for p in ("train", "val", "probe"))
        passes.append((model[0], partition))
        batch = synthetic_batch(partition, samples, model[1])
        if partition == "test" and methods[model[0]] == "original":
            # Uniform train and validation scores select the all-negative calibration rule.
            # High test confidence then reverses every target membership decision.
            batch.logits[np.arange(len(samples)), batch.labels] = 8
        if partition == "test" and methods[model[0]] == "fine_tuning":
            batch.features.fill(0)
        return batch

    monkeypatch.setattr(cli, "_extract", extract)
    for seed in range(3):
        _, training = make_manifest(seed)
        methods.update({
            r["checkpoint_sha256"]: training["jobs"][r["job"]]["method"]
            for r in training["runs"]
        })
        root = campaign / f"seed_{seed}"
        store = EvaluationStore(tmp_path / f"local_{seed}", root, identity(seed), resume=False)
        if seed == 0:
            publish = store.publish_run

            def disconnect(payload, publish=publish):
                publish(payload)
                raise ConnectionError("after metrics publication")

            monkeypatch.setattr(store, "publish_run", disconnect)
            with pytest.raises(ConnectionError):
                cli.evaluate_seed(store, tmp_path, training, rows)
            first = store.manifest["runs"][0]
            before = (root / first["metrics_path"]).read_bytes()
            store = EvaluationStore(tmp_path / "resumed", root, identity(seed), resume=True)
            cli.evaluate_seed(store, tmp_path, training, rows)
            assert (root / first["metrics_path"]).read_bytes() == before
        else:
            cli.evaluate_seed(store, tmp_path, training, rows)
        assert len(store.manifest["runs"]) == 21
        assert len(store.manifest["cache"]) == 84
        assert store.manifest["campaign_id"] == inputs.CAMPAIGN
        assert store.manifest["eval_campaign_id"] == campaign.name
        before = (root / "eval_manifest.json").read_bytes()
        restored = EvaluationStore(tmp_path / f"verified_{seed}", root, identity(seed), resume=True)
        cli.evaluate_seed(restored, tmp_path, training, rows)
        assert (root / "eval_manifest.json").read_bytes() == before
        pooled = json.loads((root / "pooled_mia.json").read_bytes())
        assert len(pooled["rows"]) == 5
        assert all(r["n_members"] == r["n_nonmembers"] == 5 for r in pooled["rows"])
        original = next(r for r in pooled["rows"] if r["method"] == "original")
        assert original["confusion"] == {"tp": 0, "fp": 5, "tn": 0, "fn": 5}
        assert original["mia_roc_auc"] == original["mia_balanced_accuracy"] == 0
        assert original["mia_advantage"] == -1
        assert original["distance_from_retrain"] == {
            "mia_roc_auc": 0.5, "mia_balanced_accuracy": 0.5, "mia_advantage": 1,
        }
    assert len(passes) == len(set(passes)) == 252
    assert sum(part == "test" for _, part in passes) == 63
    report = audit_final_evaluation(
        campaign, expected_training_commit=inputs.TRAINING, expected_eval_commit=EVAL
    )
    assert report["is_complete"], report["issues"]
    assert len(report["rows"]) == 75
    assert len({r["run_id"] for r in report["rows"]}) == 63
    assert len(report["pooled_mia_rows"]) == 15
    assert all(r["partition"] == "test" for r in report["rows"])
    for row in report["pooled_mia_rows"]:
        if row["method"] == "original":
            assert row["mia_advantage"] == -1
            assert row["dist_mia_advantage"] == 1
    for row in report["rows"]:
        assert row["counts"] == {
            p: {"retain": 61, "forget": 1} for p in inputs.PARTITIONS
        }
        # The audit flattens diagnostics for reporting. Check the nested source separately.
        path = campaign / f"seed_{row['seed']}" / "runs" / row["run_id"] / "test_metrics.json"
        source = json.loads(path.read_bytes())
        diagnostics = next(
            r["diagnostics"] for r in source["rows"] if r["target"] == row["target"]
        )
        assert diagnostics["probe"]["positive_class"] == "forget"
        assert diagnostics["mia"]["cohort"] == "target_train_vs_target_test"
        assert set(diagnostics["forget_top1_counts"]) == set(inputs.IDS) - {row["target"]}
        if row["method"] == "retrain":
            assert row["retained_agreement"] == 1
            assert row["linear_cka"] == pytest.approx(1)
            assert diagnostics["target_scores"] is diagnostics["target_top1_rate"] is None
            assert row["unavailable_reasons"]["target_scores"] == "no_target_output"
        if row["method"] == "fine_tuning":
            assert row["linear_cka"] is None
            assert row["unavailable_reasons"]["linear_cka"] == "zero_variance"
        if row["method"] == "original":
            assert diagnostics["outcomes"] == {
                "recognized": 1, "unknown": 0, "other": 0, "retain_rejected": 0,
            }
            assert sum(diagnostics["target_scores"]["histogram"]) == 1
            assert diagnostics["target_top1_rate"] == 1

    def build(name):
        return build_final_report(
            eval_root=campaign, training_commit=inputs.TRAINING, eval_commit=EVAL,
            out_dir=tmp_path / name,
        )

    built = build("reports")
    assert built["is_complete"], built["summary"]["issues"]
    assert built["summary"]["campaign_id"] == inputs.CAMPAIGN
    assert built["summary"]["eval_campaign_id"] == EVAL_CAMPAIGN
    assert built["summary"]["total_unique_runs"] == 63
    assert built["summary"]["timing_totals"]["total_compute_seconds"] == 126
    assert built["summary"]["timing_totals"]["total_mask_seconds"] == 3.75
    with Path(built["results_csv"]).open(encoding="utf-8", newline="") as stream:
        exported = list(csv.DictReader(stream))
    assert len(exported) == 75
    for row in exported:
        assert row["eval_campaign_id"] == EVAL_CAMPAIGN
        assert row["probe_positive_class"] == "forget"
        assert row["mia_cohort"] == "target_train_vs_target_test"
        assert row["count_probe_retain"] == "61" and row["count_probe_forget"] == "1"
        if row["method"] == "original":
            assert float(row["mia_advantage"]) == -1
            assert row["outcome_recognized"] == "1"
            assert float(row["target_top1_rate"]) == 1
        if row["method"] == "retrain":
            assert float(row["retained_agreement"]) == float(row["linear_cka"]) == 1
        if row["method"] == "fine_tuning":
            assert row["linear_cka"] == ""
            assert "linear_cka" in row["unavailable_reasons"]
            assert "zero_variance" in row["unavailable_reasons"]

    with Path(built["pooled_mia_per_seed_csv"]).open(encoding="utf-8", newline="") as stream:
        exported_pooled = list(csv.DictReader(stream))
    assert len(exported_pooled) == 15
    for row in exported_pooled:
        assert row["n_members"] == row["n_nonmembers"] == "5"
        if row["method"] == "original":
            assert float(row["mia_advantage"]) == -1
            assert float(row["mia_balanced_accuracy"]) == 0
            assert float(row["dist_mia_advantage"]) == 1
            assert row["fp"] == row["fn"] == "5"

    # Preserve all source revisions, metrics and file digests. Rehash only the changed
    # campaign identity so rejection cannot be attributed to a broken manifest checksum.
    manifest_path = campaign / "seed_2" / "eval_manifest.json"
    original_bytes = manifest_path.read_bytes()
    body, _ = inputs.checked_manifest(manifest_path)
    body["eval_campaign_id"] = "other_campaign"
    save_manifest(manifest_path, body)
    mixed = build("mixed_reports")
    assert not mixed["is_complete"]
    assert mixed["report_tier"] == "partial_diagnostics"
    assert any("campaign" in issue.lower() for issue in mixed["summary"]["issues"])
    assert not (tmp_path / "mixed_reports" / "complete").exists()
    manifest_path.write_bytes(original_bytes)

    # Keep the metric file intact and change only the last digest character in the journal.
    body, _ = inputs.checked_manifest(manifest_path)
    entry = body["runs"][0]
    digest = entry["metrics_sha256"]
    entry["metrics_sha256"] = digest[:-1] + ("1" if digest[-1] == "0" else "0")
    save_manifest(manifest_path, body)
    corrupt = build("corrupt_reports")
    assert not corrupt["is_complete"]
    assert any("metrics_sha256" in issue for issue in corrupt["summary"]["issues"])
    assert not (tmp_path / "corrupt_reports" / "complete").exists()
    with pytest.raises(ValueError, match="corrupt"):
        EvaluationStore(tmp_path / "bad", campaign / "seed_2", identity(2), resume=True)
