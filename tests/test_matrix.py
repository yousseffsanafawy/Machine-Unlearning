"""Offline matrix tests. All model, update and evaluation boundaries are synthetic."""

import csv
import json
import sys
from itertools import count
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from forget_me import matrix, matrix_baselines
from forget_me.experiment_02_reports import (
    audit_campaign,
    build_matrix_runner_command,
    generate_campaign_reports,
    load_and_audit_seed,
)
from forget_me.unlearning.persistence import Session
from forget_me.utils.hashing import sha256_file


def identity(seed=0):
    return {
        **matrix.plan(seed),
        "commit_sha": "a" * 40,
        "environment": {
            "gpu": "synthetic L4",
            "determinism": {"deterministic": {"warn_only": False}},
        },
    }


def samples():
    return {
        "samples": [
            {"partition": "train", "class_index": int(t[1:]), "path": f"{t}/{i}"}
            for t in matrix.plan(0)["targets"]
            for i in range(4)
        ]
    }


def rows(root):
    with (root / "reports/validation_summary.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture
def synthetic(monkeypatch):
    calls = []
    labels = {}
    clock = count(step=10)
    monkeypatch.setattr(matrix, "perf_counter", lambda: next(clock))

    def baseline(cfg, *, measure_compute):
        assert measure_compute and cfg.require_clean and cfg.deterministic_mode == "strict"
        calls.append((cfg.method, cfg.target_public_id))
        path = cfg.out_root / "fixture"
        path.mkdir(parents=True)
        torch.save({"seed": torch.tensor(cfg.seed)}, path / "model.pt")
        meta = {
            "output_checkpoint": sha256_file(path / "model.pt"),
            "compute_seconds": 2.0,
            "split_sha256": identity()["split_sha256"],
            "commit_sha": "a" * 40,
        }
        (path / "meta.json").write_text(json.dumps(meta))
        (path / "val_metrics.json").write_text('{"best_epoch": 1}')
        return path

    def unlearn(**kwargs):
        method, target = kwargs["method"], kwargs["target_index"]
        calls.append((method, f"P{target:02d}"))
        assert kwargs["original_state"]["seed"].item() == kwargs["seed"]
        assert kwargs["epochs"] == (5 if method == "fine_tuning" else 3)
        assert kwargs["lr"] == 0.01
        if method != "fine_tuning":
            vector = kwargs["random_labels"].tolist()
            assert target not in vector
            assert labels.setdefault((kwargs["seed"], target), vector) == vector
        else:
            assert kwargs["random_labels"] is None
        out = kwargs["out_dir"]
        out.mkdir(parents=True)
        path = out / "fixture.pt"
        path.write_bytes(f"{method} {target}".encode())
        mask = 0.25 if method == "salun" else 0.0
        kwargs["on_checkpoint"](
            kwargs["epochs"],
            path,
            {"compute_seconds": 1.0, "mask_seconds": mask, "update_seconds": 1.0 - mask},
        )
        return [path]

    def evaluate(path, splits, *, target_index, retrain, device):
        assert path.is_file()
        return {
            "f_predictions": np.array([0, 1]),
            "f_targets": np.array([target_index] * 2),
            "r_targets": np.array([0, 1, 2]),
            "macro_f1": 0.5,
            "target_rate": 0.0,
            "reject_rate": 0.5,
            "other_share": 0.5,
            "threshold": 0.25,
        }

    monkeypatch.setattr(matrix, "execute_run", baseline)
    monkeypatch.setattr(matrix, "train_unlearned", unlearn)
    monkeypatch.setattr(matrix, "evaluate_checkpoint_with_splits", evaluate)
    return calls


def test_plan_only(monkeypatch, tmp_path, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_matrix

    monkeypatch.setattr(run_matrix, "preflight", lambda *a: pytest.fail("unexpected preflight"))
    command = build_matrix_runner_command(
        python_executable=sys.executable,
        script_path=Path(run_matrix.__file__),
        seed=2,
        expected_commit="a" * 40,
        out_dir=tmp_path / "out",
        persist_root=tmp_path / "private",
    )
    monkeypatch.setattr(sys, "argv", command[1:])
    run_matrix.main()
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "plan" and result["job_count"] == 21
    assert not list(tmp_path.iterdir())


def test_execution_guard_precedes_device_check(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_matrix

    monkeypatch.setattr(run_matrix, "git_info", lambda: {"head": "a" * 40, "status": " M dirty"})
    monkeypatch.setattr(run_matrix, "runtime", lambda *a, **kw: pytest.fail("unexpected GPU check"))
    with pytest.raises(RuntimeError, match="clean checkout"):
        run_matrix.preflight(identity(), "a" * 40)
    monkeypatch.setattr(run_matrix, "git_info", lambda: {"head": "a" * 40, "status": ""})
    monkeypatch.setattr(run_matrix, "runtime", lambda *a, **kw: {"gpu": "CPU"})
    with pytest.raises(RuntimeError, match="L4"):
        run_matrix.preflight(identity(), "a" * 40)


def test_three_seeds_and_reports(tmp_path, synthetic, monkeypatch):
    campaign = tmp_path / "campaign"
    expected_commit = identity()["commit_sha"]
    produce = matrix._produce
    all_rows = []
    for seed in range(3):
        root = campaign / f"seed_{seed}"
        local = tmp_path / f"out{seed}"
        if seed == 1:

            def disconnect(*args):
                if len(synthetic) == 23:
                    raise ConnectionError("synthetic disconnect before the third job")
                return produce(*args)

            monkeypatch.setattr(matrix, "_produce", disconnect)
            with pytest.raises(ConnectionError):
                matrix.run_seed(identity(seed), samples(), local, root)
            assert len(rows(root)) == 6
            prior = json.loads((root / "run_manifest.json").read_bytes())["runs"]
            monkeypatch.setattr(matrix, "_produce", produce)
            manifest = matrix.run_seed(
                identity(seed), samples(), tmp_path / "resume1", root, resume=True
            )
            assert manifest["runs"][:2] == prior
            assert manifest["runs"][2]["attempt"] == 2
        else:
            manifest = matrix.run_seed(identity(seed), samples(), local, root)
        assert manifest["status"] == "complete"
        assert manifest["commit_sha"] == expected_commit
        assert len(manifest["runs"]) == len(manifest["jobs"]) == 21
        assert len(manifest["baseline_audit"]) == 6
        assert all(not v["reused"] for v in manifest["baseline_audit"].values())
        assert len(manifest["labels"]) == 5
        assert manifest["validation_summary_sha256"] == sha256_file(
            root / "reports/validation_summary.csv"
        )
        assert manifest["events_sha256"] == sha256_file(root / "reports/events.jsonl")
        table = rows(root)
        audit = load_and_audit_seed(root, seed)
        assert audit["is_complete"], audit["issues"]
        assert len(audit["unique_runs"]) == 21
        assert audit["timing"]["total_unique_compute_seconds"] == 27
        assert audit["timing"]["total_unique_elapsed_seconds"] == 210
        assert len(table) == 25 and len({r["run_id"] for r in table}) == 21
        assert len({(r["target"], r["method"]) for r in table}) == 25
        assert tuple(table[0]) == matrix.COLUMNS
        for row in table:
            assert (row["n_retain"], row["n_forget"]) == ("3", "2")
            assert row["agreement"] == ("" if row["method"] == "retrain" else "1.0")
        all_rows.extend(table)
    assert len(all_rows) == 75 and len(synthetic) == 63
    assert len({r["run_id"] for r in all_rows}) == 63
    assert sum(float(row["compute_seconds"]) for row in all_rows) == 105
    campaign_audit = audit_campaign(campaign, expected_commit=expected_commit)
    assert campaign_audit["is_complete"], campaign_audit["issues"]
    assert campaign_audit["total_rows"] == 75
    assert campaign_audit["total_unique_jobs"] == 63
    assert len(campaign_audit["unique_runs"]) == 63
    assert campaign_audit["timing"]["total_unique_compute_seconds"] == 81
    assert campaign_audit["timing"]["total_unique_elapsed_seconds"] == 630
    report = generate_campaign_reports(campaign_dir=campaign, expected_commit=expected_commit)
    assert report["report_tier"] == "complete"
    assert Path(report["output_dir"]).name == "complete"
    assert report["summary"]["is_complete"]
    assert report["summary"]["timing"] == campaign_audit["timing"]
    assert report["summary"]["timing"]["total_mask_seconds"] == 3.75
    with Path(report["validation_by_target_seed_csv"]).open(newline="", encoding="utf-8") as stream:
        published = list(csv.DictReader(stream))
    assert len(published) == 75
    assert {
        (row["seed"], row["target"], row["method"], row["run_id"]) for row in published
    } == {(row["seed"], row["target"], row["method"], row["run_id"]) for row in all_rows}
    assert len(report["generated_graphs"]) == 4
    assert all(Path(path).is_file() for path in report["generated_graphs"])


@pytest.mark.parametrize("damage", ["duplicate", "parent", "labels", "summary", "lost_job"])
def test_resume_rejects_conflicting_evidence(tmp_path, synthetic, damage, monkeypatch):
    root = tmp_path / "persistent"
    source = identity()
    produce = matrix._produce

    def stop_after_three(*args):
        if len(synthetic) == 3:
            raise ConnectionError("fixture")
        return produce(*args)

    monkeypatch.setattr(matrix, "_produce", stop_after_three)
    with pytest.raises(ConnectionError):
        matrix.run_seed(source, samples(), tmp_path / "out", root)
    session = Session(tmp_path / "edit", root, resume=True)
    manifest = session.load_manifest()
    if damage == "duplicate":
        manifest["attempts"].append(manifest["attempts"][0])
        session.save_manifest(manifest)
    elif damage == "lost_job":
        # A valid outer checksum alone cannot certify the completed registry.
        manifest["attempts"].pop(2)
        manifest["runs"].pop(2)
        session.save_manifest(manifest)
    elif damage == "parent":
        manifest["attempts"][2]["parent_sha256"] = "0" * 64
        session.save_manifest(manifest)
    elif damage == "labels":
        (root / next(iter(manifest["labels"]))).write_bytes(b"changed")
    else:
        (root / "reports/validation_summary.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Duplicate|parent|corrupt|completion events"):
        matrix.run_seed(source, samples(), tmp_path / "resume", root, resume=True)
    assert len(synthetic) == 3


def test_interruption_before_first_manifest_preserves_evidence(tmp_path, monkeypatch, synthetic):
    root = tmp_path / "campaign" / "seed_0"
    root.mkdir(parents=True)

    def disconnect(*args):
        raise ConnectionError("before initial manifest")

    monkeypatch.setattr(Session, "save_manifest", disconnect)
    with pytest.raises(ConnectionError):
        matrix.run_seed(identity(), samples(), tmp_path / "out", root)
    assert not (root / "run_manifest.json").exists()
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert len(before) == 5
    for resume in (False, True):
        with pytest.raises(ValueError, match="Preserve it.*fresh campaign"):
            matrix.run_seed(
                identity(), samples(), tmp_path / f"retry_{resume}", root, resume=resume
            )
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert not synthetic


def test_interrupted_attempt_resume_and_collisions(tmp_path, monkeypatch, synthetic):
    root = tmp_path / "persistent"
    source = identity()
    produce = matrix._produce

    def stop(*args):
        path = produce(*args)
        if len(synthetic) == 3:
            raise ConnectionError("fixture")
        return path

    monkeypatch.setattr(matrix, "_produce", stop)
    with pytest.raises(ConnectionError):
        matrix.run_seed(source, samples(), tmp_path / "out", root)
    assert len(rows(root)) == 6
    previous = {path: path.read_bytes() for path in (root / "runs").rglob("*") if path.is_file()}
    with pytest.raises(FileExistsError):
        matrix.run_seed(source, samples(), tmp_path / "fresh", root)
    with pytest.raises(FileExistsError):
        matrix.run_seed(source, samples(), tmp_path / "out", root, resume=True)
    monkeypatch.setattr(matrix, "_produce", produce)
    result = matrix.run_seed(source, samples(), tmp_path / "resumed", root, resume=True)
    assert len(result["attempts"]) == len(synthetic) == 22
    assert result["runs"][2]["attempt"] == 2
    assert all(path.read_bytes() == data for path, data in previous.items())
    assert len(rows(root)) == 25
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    matrix.run_seed(source, samples(), tmp_path / "verified", root, resume=True)
    assert len(synthetic) == 22
    assert all(path.read_bytes() == data for path, data in before.items())
    with pytest.raises(ValueError, match="Incompatible"):
        matrix.run_seed(
            {**source, "commit_sha": "b" * 40}, samples(), tmp_path / "changed", root, resume=True
        )
    (root / result["runs"][0]["checkpoint"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt"):
        matrix.run_seed(source, samples(), tmp_path / "corrupt", root, resume=True)


def test_disconnect_between_report_writes(tmp_path, monkeypatch, synthetic):
    root = tmp_path / "persistent"
    save = Session.save

    def interrupt(self, relative, contents, **kwargs):
        if relative == "reports/events.jsonl" and len(synthetic) == 1:
            raise ConnectionError("fixture")
        return save(self, relative, contents, **kwargs)

    monkeypatch.setattr(Session, "save", interrupt)
    with pytest.raises(ConnectionError):
        matrix.run_seed(identity(), samples(), tmp_path / "out", root)
    monkeypatch.setattr(Session, "save", save)
    manifest = matrix.run_seed(identity(), samples(), tmp_path / "resume", root, resume=True)
    assert len(synthetic) == 21
    assert "previous_reports" not in manifest
    assert load_and_audit_seed(root, 0)["is_complete"]


def test_reuse_requires_independently_reviewed_evidence(tmp_path, monkeypatch):
    source = identity(1)
    name = "original_s1"
    job = source["jobs"][name]
    folder = tmp_path / name
    folder.mkdir()
    model = torch.nn.Linear(2, 62)
    torch.save(model.state_dict(), folder / "model.pt")
    assert not matrix_baselines.audit(tmp_path, name, job, source)["reused"]
    config = {
        "method": "original",
        "target_public_id": None,
        "seed": 1,
        "epochs": 15,
        "limit": 0,
        "lr": 0.0001,
        "weight_decay": 0.0001,
        "batch_size": 32,
        "num_workers": 0,
        "require_clean": True,
        "deterministic_mode": "strict",
    }
    meta = {
        **config,
        "num_classes": 62,
        "git_clean": True,
        "git_dirty": False,
        "status": "complete",
        "commit_sha": source["commit_sha"],
        "split_sha256": source["split_sha256"],
        "output_checkpoint": sha256_file(folder / "model.pt"),
        "source_checkpoint": None,
        "device": "cuda",
        "compute_seconds": 10,
        "deterministic": {
            "mode": "strict",
            "deterministic": source["environment"]["determinism"]["deterministic"],
        },
    }
    history = [{"epoch": i, "macro_f1": i / 20} for i in range(1, 16)]
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    (folder / "meta.json").write_text(json.dumps(meta))
    (folder / "val_metrics.json").write_text(
        json.dumps({"history": history, "best_epoch": 15, "val_macro_f1": 0.75})
    )
    evidence = {
        "files": {p.name: sha256_file(p) for p in folder.iterdir()},
        "recipe": job["settings"],
        "environment": source["environment"],
        "data_sha256": source["config_hashes"]["data"],
        "mapping": {str(i): i for i in range(62)},
        "timing": {
            "protocol": "synchronized_optimizer_steps_v1",
            "compute_seconds": 10,
            "elapsed_seconds": 15,
        },
    }
    path = folder / "matrix_evidence.json"
    path.write_text(json.dumps(evidence))
    assert not matrix_baselines.audit(tmp_path, name, job, source)["reused"]
    monkeypatch.setattr(matrix_baselines, "build_model", lambda *a, **kw: torch.nn.Linear(2, 62))
    monkeypatch.setitem(matrix_baselines.APPROVED_EVIDENCE, name, sha256_file(path))
    assert matrix_baselines.audit(tmp_path, name, job, source)["reused"]
    for key in ("recipe", "environment", "mapping", "timing", "data_sha256"):
        path.write_text(json.dumps({**evidence, key: {}}))
        monkeypatch.setitem(matrix_baselines.APPROVED_EVIDENCE, name, sha256_file(path))
        assert not matrix_baselines.audit(tmp_path, name, job, source)["reused"]
    path.write_text(json.dumps(evidence))
    monkeypatch.setitem(matrix_baselines.APPROVED_EVIDENCE, name, sha256_file(path))
    (folder / "model.pt").write_bytes(b"tampered")
    assert not matrix_baselines.audit(tmp_path, name, job, source)["reused"]
