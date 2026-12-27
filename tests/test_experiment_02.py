"""Offline synthetic tests for Experiment 02 notebook and validation coordinator."""

from __future__ import annotations

import ast
import csv
import json
import statistics
from hashlib import sha256
from pathlib import Path

import pytest

from forget_me.experiment_02_reports import (
    EXPECTED_EXPERIMENT_ID,
    EXPECTED_JOBS_PER_SEED,
    EXPECTED_TOTAL_JOBS,
    EXPECTED_TOTAL_ROWS,
    MATRIX_METHODS,
    MATRIX_SEEDS,
    MATRIX_TARGETS,
    REQUIRED_CONFIG_HASH_KEYS,
    SHARED_SEED_CSV_COLUMNS,
    SOL_EXTRA_CSV_COLUMNS,
    audit_campaign,
    build_matrix_runner_command,
    build_runtime_assignment_guide,
    check_quota_and_storage,
    format_campaign_summary,
    generate_campaign_reports,
    load_and_audit_seed,
    plan_and_preflight_seeds,
    stage_optional_baseline_candidates,
    validate_campaign_id,
    validate_resume_seeds,
    validate_seeds_selection,
)
from forget_me.utils.hashing import canonical_json_bytes, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP02_NOTEBOOK = REPO_ROOT / "notebooks" / "experiment_02_colab.ipynb"
PILOT_NOTEBOOK = REPO_ROOT / "notebooks" / "tuning_p25_colab.ipynb"
FAKE_COMMIT = "43ce030" + "a" * 33
OTHER_COMMIT = "9999999" + "b" * 33
FAKE_SPLIT_SHA = "2" * 64
OTHER_SPLIT_SHA = "3" * 64
FAKE_CONFIG_HASHES = {k: f"{i + 1:x}" * 64 for i, k in enumerate(REQUIRED_CONFIG_HASH_KEYS)}


def _expected_jobs_dict(seed: int) -> dict[str, dict[str, object]]:
    jobs: dict[str, dict[str, object]] = {
        f"original_s{seed}": {"method": "original", "target": None, "parent": None}
    }
    for target in MATRIX_TARGETS:
        jobs[f"retrain_{target}_s{seed}"] = {"method": "retrain", "target": target, "parent": None}
        for method in ("fine_tuning", "rl", "salun"):
            jobs[f"{method}_{target}_s{seed}"] = {
                "method": method,
                "target": target,
                "parent": f"original_s{seed}",
            }
    return jobs


def _write_synthetic_seed(
    campaign_dir: Path,
    *,
    seed: int,
    commit_sha: str = FAKE_COMMIT,
    experiment: str = EXPECTED_EXPERIMENT_ID,
    split_sha256: str = FAKE_SPLIT_SHA,
    config_hashes: dict[str, str] | None = None,
    gpu: str = "NVIDIA L4",
    status: str = "complete",
    reuse_seed0_baselines: bool = False,
    drop_last_row: bool = False,
    duplicate_first_row: bool = False,
    collapse_to_20_run_ids: bool = False,
    omit_csv_digest: bool = False,
    omit_events_digest: bool = False,
    corrupt_manifest: bool = False,
    tamper_csv_after_manifest: bool = False,
    tamper_events_after_manifest: bool = False,
) -> Path:
    seed_dir = campaign_dir / f"seed_{seed}"
    reports_dir = seed_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    jobs = _expected_jobs_dict(seed)
    runs_by_job: dict[str, dict[str, object]] = {}
    rows: list[dict[str, object]] = []

    for t_idx, target in enumerate(MATRIX_TARGETS):
        n_forget = 6 + t_idx
        n_retain = 299 - n_forget
        for m_idx, method in enumerate(MATRIX_METHODS):
            job_name = f"original_s{seed}" if method == "original" else f"{method}_{target}_s{seed}"
            reused = bool(
                reuse_seed0_baselines
                and seed == 0
                and (method == "original" or (method == "retrain" and target == "P25"))
            )
            run_id = f"{job_name}_a0001"
            compute_s = 120.0 if method in ("original", "retrain") else 10.0 + m_idx
            mask_s = 0.05 if method == "salun" else 0.0
            elapsed_s = compute_s + 2.0
            new_compute_s = 0.0 if reused else compute_s
            new_elapsed_s = 0.0 if reused else elapsed_s

            if job_name not in runs_by_job:
                runs_by_job[job_name] = {
                    "job": job_name,
                    "run_id": run_id,
                    "status": "complete",
                    "reused": reused,
                }

            macro_f1 = round(0.84 + 0.01 * seed + 0.005 * m_idx - 0.002 * t_idx, 6)
            target_rate = 1.0 if method == "original" else 0.0
            reject_rate = 0.0 if method == "original" else round(0.25 + 0.05 * m_idx, 6)
            other_share = round(1.0 - target_rate - reject_rate, 6)
            agreement = "" if method == "retrain" else round(0.20 + 0.10 * seed, 6)

            rows.append(
                {
                    "seed": seed,
                    "target": target,
                    "method": method,
                    "n_retain": n_retain,
                    "n_forget": n_forget,
                    "macro_f1": macro_f1,
                    "target_rate": target_rate,
                    "reject_rate": reject_rate,
                    "other_share": other_share,
                    "agreement": agreement,
                    "compute_seconds": compute_s,
                    "mask_seconds": mask_s,
                    "elapsed_seconds": elapsed_s,
                    "reused": reused,
                    "run_id": run_id,
                    "gpu": gpu,
                    "new_compute_seconds": new_compute_s,
                    "new_elapsed_seconds": new_elapsed_s,
                }
            )

    if collapse_to_20_run_ids:
        # Force two distinct non-original rows to share one run_id (20 unique IDs in 25 rows).
        rows[-1]["run_id"] = rows[-2]["run_id"]
    if drop_last_row:
        rows = rows[:-1]
    if duplicate_first_row:
        rows.append(dict(rows[0]))

    csv_path = reports_dir / "validation_summary.csv"
    fieldnames = [*SHARED_SEED_CSV_COLUMNS, *SOL_EXTRA_CSV_COLUMNS]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    events_path = reports_dir / "events.jsonl"
    events_path.write_text(
        json.dumps({"event": "seed_complete", "seed": seed, "status": status}) + "\n",
        encoding="utf-8",
    )

    manifest_body: dict[str, object] = {
        "experiment": experiment,
        "status": status,
        "seed": seed,
        "commit_sha": commit_sha,
        "split_sha256": split_sha256,
        "config_hashes": dict(FAKE_CONFIG_HASHES if config_hashes is None else config_hashes),
        "targets": list(MATRIX_TARGETS),
        "jobs": jobs,
        "runs": list(runs_by_job.values()),
        "attempts": list(runs_by_job.values()),
        "events": [{"event": "seed_complete", "seed": seed}],
    }
    if not omit_csv_digest:
        manifest_body["validation_summary_sha256"] = sha256_file(csv_path)
    if not omit_events_digest:
        manifest_body["events_sha256"] = sha256_file(events_path)

    manifest_sha = sha256(canonical_json_bytes(manifest_body)).hexdigest()
    if corrupt_manifest:
        manifest_sha = "0" * 64
    manifest = {**manifest_body, "manifest_sha256": manifest_sha}
    (seed_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if tamper_csv_after_manifest:
        with csv_path.open("a", encoding="utf-8") as fh:
            fh.write("\n")
    if tamper_events_after_manifest:
        with events_path.open("a", encoding="utf-8") as fh:
            fh.write('{"event":"tampered"}\n')

    return seed_dir


def test_experiment_02_notebook_syntax_and_safety_contract() -> None:
    assert EXP02_NOTEBOOK.is_file()
    assert PILOT_NOTEBOOK.is_file()

    nb = json.loads(EXP02_NOTEBOOK.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 7

    full_source = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    for forbidden in (
        "github.com",
        "allow_test=True",
        "drive.google.com",
        "run_unlearning.py",
        "exp02_campaign_unassigned",
    ):
        assert forbidden not in full_source

    first_code = "".join(code_cells[0].get("source", []))
    assert 'os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"' in first_code
    assert 'CAMPAIGN_ID = ""' in first_code
    assert "SEEDS_TO_RUN = [0]" in first_code
    assert "OPERATOR_ESTIMATED_CU_PER_SEED = None" in first_code
    assert "OPERATOR_ESTIMATED_MINUTES_PER_SEED = None" in first_code
    assert "EXECUTE_MATRIX = False" in full_source
    assert "CONFIRM_MATRIX_EXECUTION = False" in full_source
    assert "RESUME_SEEDS = []" in full_source
    assert "RUN_COORDINATOR = False" in full_source
    assert "requirements-colab-l4.txt" in full_source
    assert "run_matrix.py" in full_source
    assert "expected_commit=EXPECTED_COMMIT" in full_source

    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        ast.parse(src, filename=f"experiment_02_colab.ipynb:cell_{idx}")


def test_campaign_id_validation_and_operator_quota_inputs(tmp_path: Path) -> None:
    assert validate_campaign_id("exp02_l4_20261227_01") == "exp02_l4_20261227_01"
    for bad in ("", "   ", "exp02_campaign_unassigned", "default", "todo", "../escape", "a/b"):
        with pytest.raises(ValueError):
            validate_campaign_id(bad)

    assert validate_seeds_selection([0]) == [0]
    assert validate_seeds_selection([0, 1, 2]) == [0, 1, 2]
    assert validate_resume_seeds([0, 1, 2], [0, 2]) == [0, 2]
    with pytest.raises(ValueError):
        validate_resume_seeds([0, 1], [2])

    for n_rt in (1, 2, 3):
        guide = build_runtime_assignment_guide(available_runtimes=n_rt)
        assert len(guide["assignments"]) == n_rt
        assigned = [s for item in guide["assignments"] for s in item["seeds"]]
        assert sorted(assigned) == [0, 1, 2]

    # Without operator-supplied CU/duration estimates, nothing is fabricated.
    unestimated = check_quota_and_storage(
        runtime_root=tmp_path / "rt",
        persist_campaign_dir=tmp_path / "drive",
        seeds=[0, 1, 2],
        available_compute_units=100.0,
        min_runtime_free_gib=0.0,
        min_drive_free_gib_per_seed=0.0,
    )
    assert unestimated["quota_status"] == "operator_input_required"
    assert unestimated["estimate_source"] == "not_supplied"
    assert unestimated["operator_estimated_cu_total"] is None
    assert unestimated["operator_estimated_minutes_total"] is None

    # With operator-supplied estimates, quota comparison works accurately.
    low = check_quota_and_storage(
        runtime_root=tmp_path / "rt",
        persist_campaign_dir=tmp_path / "drive",
        seeds=[0, 1, 2],
        available_compute_units=2.0,
        operator_estimated_cu_per_seed=1.5,
        operator_estimated_minutes_per_seed=30.0,
        min_runtime_free_gib=0.0,
        min_drive_free_gib_per_seed=0.0,
    )
    assert low["estimate_source"] == "operator_supplied"
    assert low["quota_status"] == "insufficient"
    assert low["operator_estimated_cu_total"] == pytest.approx(4.5)
    assert low["operator_estimated_minutes_total"] == pytest.approx(90.0)


def test_per_seed_resume_mixed_queue_and_fail_fast_rejection(tmp_path: Path) -> None:
    campaign = tmp_path / "exp02_l4_01"
    (campaign / "seed_0").mkdir(parents=True)
    (campaign / "seed_0" / "run_manifest.json").write_text("{}", encoding="utf-8")

    # Valid mixed queue: resume interrupted seed 0, start fresh seeds 1 and 2.
    plans = plan_and_preflight_seeds(
        seeds=[0, 1, 2],
        resume_seeds=[0],
        persist_campaign_dir=campaign,
        min_free_gib_per_seed=0.0,
    )
    assert plans[0]["resume"] is True
    assert plans[1]["resume"] is False
    assert plans[2]["resume"] is False

    # Invalid: seed 2 in resume_seeds without manifest -> fails BEFORE creating seed_1.
    bad_campaign = tmp_path / "exp02_l4_bad"
    (bad_campaign / "seed_0").mkdir(parents=True)
    (bad_campaign / "seed_0" / "run_manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="seed_2"):
        plan_and_preflight_seeds(
            seeds=[0, 1, 2],
            resume_seeds=[0, 2],
            persist_campaign_dir=bad_campaign,
            min_free_gib_per_seed=0.0,
        )
    assert not (bad_campaign / "seed_1").exists()

    # Invalid: uninitialized non-empty directory without manifest cannot resume or overwrite.
    uninit = tmp_path / "exp02_l4_uninit"
    (uninit / "seed_0" / "runs").mkdir(parents=True)
    with pytest.raises(ValueError, match="fresh CAMPAIGN_ID"):
        plan_and_preflight_seeds(
            seeds=[0],
            resume_seeds=[0],
            persist_campaign_dir=uninit,
            min_free_gib_per_seed=0.0,
        )
    with pytest.raises(ValueError, match="fresh CAMPAIGN_ID"):
        plan_and_preflight_seeds(
            seeds=[0],
            resume_seeds=[],
            persist_campaign_dir=uninit,
            min_free_gib_per_seed=0.0,
        )


def test_stage_optional_baseline_candidates_preserves_bytes_and_no_auto_credit(
    tmp_path: Path,
) -> None:
    src_root = tmp_path / "drive_baselines"
    (src_root / "original_P25_s0_rep_a_ea2e4948").mkdir(parents=True)
    (src_root / "original_P25_s0_rep_a_ea2e4948" / "model.pt").write_bytes(b"fake-orig-bytes")
    (src_root / "retrain_P25_s0").mkdir(parents=True)
    (src_root / "retrain_P25_s0" / "model.pt").write_bytes(b"fake-retrain-bytes")
    (src_root / "unrelated_folder").mkdir(parents=True)

    dest = tmp_path / "local_candidates"
    res = stage_optional_baseline_candidates(
        source_roots=[src_root],
        dest_baseline_root=dest,
        seeds=[0],
    )
    assert res["staged_count"] == 2
    assert "unrelated_folder" in res["skipped_unrecognized"]
    for item in res["staged_candidates"]:
        assert item["reuse_credit_granted"] is False
        assert "matrix_evidence.json" in item["missing_option_b_files"]


def test_build_matrix_runner_command_matches_sol_interface_and_gates(tmp_path: Path) -> None:
    out_dir = tmp_path / "local_seed_0"
    persist_dir = tmp_path / "drive_seed_0"
    baseline_dir = tmp_path / "local_baselines"

    plan_cmd = build_matrix_runner_command(
        python_executable="python",
        script_path=Path("scripts/run_matrix.py"),
        seed=0,
        expected_commit=FAKE_COMMIT,
        out_dir=out_dir,
        persist_root=persist_dir,
        baseline_root=baseline_dir,
    )
    assert "--execute" not in plan_cmd
    assert "--resume" not in plan_cmd
    assert "--baseline-root" in plan_cmd

    with pytest.raises(RuntimeError):
        build_matrix_runner_command(
            python_executable="python",
            script_path=Path("scripts/run_matrix.py"),
            seed=0,
            expected_commit=FAKE_COMMIT,
            out_dir=out_dir,
            persist_root=persist_dir,
            execute=True,
            confirm_execute=False,
        )

    exec_cmd = build_matrix_runner_command(
        python_executable="python",
        script_path=Path("scripts/run_matrix.py"),
        seed=1,
        expected_commit=FAKE_COMMIT,
        out_dir=out_dir,
        persist_root=persist_dir,
        execute=True,
        confirm_execute=True,
        resume=True,
    )
    assert "--execute" in exec_cmd
    assert "--resume" in exec_cmd

    out_dir.mkdir(parents=True)
    (out_dir / "stale.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build_matrix_runner_command(
            python_executable="python",
            script_path=Path("scripts/run_matrix.py"),
            seed=0,
            expected_commit=FAKE_COMMIT,
            out_dir=out_dir,
            persist_root=persist_dir,
            resume=True,
        )


def test_coordinator_complete_3_seed_campaign_writes_complete_dir(tmp_path: Path) -> None:
    campaign_dir = tmp_path / "campaign_complete"
    for seed in MATRIX_SEEDS:
        _write_synthetic_seed(
            campaign_dir,
            seed=seed,
            gpu="NVIDIA L4",
            reuse_seed0_baselines=(seed == 0),
        )

    report = generate_campaign_reports(campaign_dir=campaign_dir, expected_commit=FAKE_COMMIT)
    summary = report["summary"]
    assert report["report_tier"] == "complete"
    assert Path(report["output_dir"]).name == "complete"
    assert not (Path(report["reports_dir"]) / "partial_diagnostics").exists()

    assert summary["is_complete"] is True
    assert summary["complete_seeds"] == [0, 1, 2]
    assert summary["excluded_seeds"] == []
    assert summary["total_unique_jobs"] == EXPECTED_TOTAL_JOBS
    assert summary["total_rows"] == EXPECTED_TOTAL_ROWS
    assert summary["mixed_hardware"] is False

    timing = summary["timing"]
    assert timing["unique_run_ids"] == EXPECTED_TOTAL_JOBS
    assert timing["reused_runs"] == 2
    assert timing["fresh_runs"] == 61
    assert timing["historical_compute_seconds"] == pytest.approx(240.0)
    assert timing["historical_compute_seconds"] + timing["new_compute_seconds"] == pytest.approx(
        timing["total_unique_compute_seconds"]
    )

    across = {row["method"]: row for row in summary["across_seeds_summary"]}
    assert across["retrain"]["agreement_mean"] is None
    assert across["retrain"]["agreement_sd"] is None
    expected_ft_seed_means = [
        statistics.fmean(0.84 + 0.01 * s + 0.005 * 2 - 0.002 * t for t in range(5))
        for s in (0, 1, 2)
    ]
    assert across["fine_tuning"]["macro_f1_sd"] == pytest.approx(
        statistics.stdev(expected_ft_seed_means), abs=1e-5
    )

    assert len(report["generated_graphs"]) == 4
    for gpath in report["generated_graphs"]:
        assert Path(gpath).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    text = format_campaign_summary(report)
    assert "COMPLETE" in text
    assert "VALIDATION ONLY" in text
    assert "reused=2, fresh=61" in text


def test_coordinator_rejects_mixed_commits_and_excludes_invalid_seed(tmp_path: Path) -> None:
    camp = tmp_path / "campaign_mixed_commit"
    _write_synthetic_seed(camp, seed=0, commit_sha=FAKE_COMMIT)
    _write_synthetic_seed(camp, seed=1, commit_sha=FAKE_COMMIT)
    _write_synthetic_seed(camp, seed=2, commit_sha=OTHER_COMMIT)

    rep = generate_campaign_reports(campaign_dir=camp, expected_commit=FAKE_COMMIT)
    summary = rep["summary"]
    assert rep["report_tier"] == "partial_diagnostics"
    assert Path(rep["output_dir"]).name == "partial_diagnostics"
    assert not (Path(rep["reports_dir"]) / "complete").exists()
    assert summary["is_complete"] is False
    assert summary["complete_seeds"] == [0, 1]
    assert summary["excluded_seeds"] == [2]
    assert summary["seed_status"]["2"]["included_in_comparisons"] is False
    assert summary["total_rows"] == 50
    assert summary["total_unique_jobs"] == 42

    # Verify seed 2 rows were excluded from the comparison CSV.
    with Path(rep["validation_by_target_seed_csv"]).open(encoding="utf-8", newline="") as fh:
        csv_seeds = {int(r["seed"]) for r in csv.DictReader(fh)}
    assert csv_seeds == {0, 1}


def test_coordinator_rejects_missing_hashes_20_ids_in_25_rows_and_corrupt_files(
    tmp_path: Path,
) -> None:
    # 1. Missing CSV digest and missing events digest are hard failures.
    c_hash = tmp_path / "campaign_missing_hashes"
    _write_synthetic_seed(c_hash, seed=0, omit_csv_digest=True)
    _write_synthetic_seed(c_hash, seed=1, omit_events_digest=True)
    _write_synthetic_seed(c_hash, seed=2)
    a_hash = audit_campaign(c_hash, expected_commit=FAKE_COMMIT)
    assert a_hash["is_complete"] is False
    assert a_hash["complete_seeds"] == [2]
    assert a_hash["excluded_seeds"] == [0, 1]
    assert any("validation_summary_sha256" in i for i in a_hash["issues"])
    assert any("events_sha256" in i for i in a_hash["issues"])

    # 2. 20 distinct run_ids in 25 rows fails seed completeness and is excluded.
    c_ids = tmp_path / "campaign_20_ids"
    _write_synthetic_seed(c_ids, seed=0, collapse_to_20_run_ids=True)
    _write_synthetic_seed(c_ids, seed=1)
    _write_synthetic_seed(c_ids, seed=2)
    a_ids = audit_campaign(c_ids, expected_commit=FAKE_COMMIT)
    assert a_ids["is_complete"] is False
    assert a_ids["complete_seeds"] == [1, 2]
    assert a_ids["excluded_seeds"] == [0]
    assert a_ids["total_unique_jobs"] == 2 * EXPECTED_JOBS_PER_SEED
    assert any("non-Original rows share duplicate run_id" in i for i in a_ids["issues"])

    # 3. Inconsistent split_sha256 across seeds fails campaign completeness.
    c_split = tmp_path / "campaign_split_drift"
    _write_synthetic_seed(c_split, seed=0, split_sha256=FAKE_SPLIT_SHA)
    _write_synthetic_seed(c_split, seed=1, split_sha256=OTHER_SPLIT_SHA)
    _write_synthetic_seed(c_split, seed=2, split_sha256=FAKE_SPLIT_SHA)
    a_split = audit_campaign(c_split, expected_commit=FAKE_COMMIT)
    assert a_split["is_complete"] is False
    assert a_split["complete_seeds"] == []
    assert any("Inconsistent split_sha256" in i for i in a_split["issues"])

    # 4. Corrupted manifest checksum, tampered CSV, tampered events, duplicate/missing rows.
    c_corrupt = tmp_path / "campaign_corrupt"
    s0 = _write_synthetic_seed(c_corrupt, seed=0, corrupt_manifest=True)
    assert load_and_audit_seed(s0, 0, expected_commit=FAKE_COMMIT)["manifest_valid"] is False

    s1 = _write_synthetic_seed(c_corrupt, seed=1, tamper_csv_after_manifest=True)
    s1_res = load_and_audit_seed(s1, 1, expected_commit=FAKE_COMMIT)
    assert s1_res["is_complete"] is False
    assert any("validation_summary.csv SHA-256 mismatch" in i for i in s1_res["issues"])

    s2 = _write_synthetic_seed(c_corrupt, seed=2, tamper_events_after_manifest=True)
    s2_res = load_and_audit_seed(s2, 2, expected_commit=FAKE_COMMIT)
    assert s2_res["is_complete"] is False
    assert any("events.jsonl SHA-256 mismatch" in i for i in s2_res["issues"])

    # 5. Mixed GPU hardware across valid seeds is flagged without marking invalid.
    c_gpu = tmp_path / "campaign_mixed_gpu"
    _write_synthetic_seed(c_gpu, seed=0, gpu="NVIDIA L4")
    _write_synthetic_seed(c_gpu, seed=1, gpu="Tesla T4")
    _write_synthetic_seed(c_gpu, seed=2, gpu="NVIDIA L4")
    a_gpu = audit_campaign(c_gpu, expected_commit=FAKE_COMMIT)
    assert a_gpu["mixed_hardware"] is True
    assert any("Mixed GPU hardware" in i for i in a_gpu["issues"])
