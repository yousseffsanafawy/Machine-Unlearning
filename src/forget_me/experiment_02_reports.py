"""Experiment 02 (full 63-run matrix) Colab helpers and validation coordinator.

This module supports ``notebooks/experiment_02_colab.ipynb`` and aggregates
completed per-seed validation outputs produced by ``scripts/run_matrix.py``.
It never duplicates training, unlearning, or Option B baseline reuse-audit
logic, and never accesses test or probe partitions.
"""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
import statistics
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Any

from forget_me.colab_tuning import preflight_writable_session
from forget_me.utils.hashing import canonical_json_bytes, sha256_file

MATRIX_SEEDS: tuple[int, ...] = (0, 1, 2)
MATRIX_TARGETS: tuple[str, ...] = ("P25", "P21", "P24", "P05", "P58")
MATRIX_METHODS: tuple[str, ...] = ("original", "retrain", "fine_tuning", "rl", "salun")
METHOD_DISPLAY_LABELS: dict[str, str] = {
    "original": "Original",
    "retrain": "Retrain",
    "fine_tuning": "Fine-tuning",
    "rl": "Random Labeling",
    "salun": "SalUn (50%)",
}

EXPECTED_EXPERIMENT_ID = "02"
EXPECTED_JOBS_PER_SEED = 21
EXPECTED_ROWS_PER_SEED = 25
EXPECTED_TOTAL_JOBS = 63
EXPECTED_TOTAL_ROWS = 75

REQUIRED_CONFIG_HASH_KEYS: tuple[str, ...] = (
    "targets",
    "data",
    "model",
    "fine_tuning",
    "rl",
    "salun",
)
KNOWN_LOOSE_SEED0_CANDIDATES: tuple[str, ...] = (
    "original_P25_s0_rep_a_ea2e4948",
    "retrain_P25_s0_retrain_bc17f8e3",
)
BASELINE_CANDIDATE_FILES: tuple[str, ...] = (
    "model.pt",
    "meta.json",
    "config.yaml",
    "val_metrics.json",
    "matrix_evidence.json",
)

SHARED_SEED_CSV_COLUMNS: tuple[str, ...] = (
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
)
SOL_EXTRA_CSV_COLUMNS: tuple[str, ...] = (
    "new_compute_seconds",
    "new_elapsed_seconds",
)
METRIC_COLUMNS: tuple[str, ...] = (
    "macro_f1",
    "target_rate",
    "reject_rate",
    "other_share",
    "agreement",
)

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_CAMPAIGN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$")
_PLACEHOLDER_CAMPAIGN_IDS = frozenset(
    {
        "exp02_campaign_unassigned",
        "unassigned",
        "default",
        "placeholder",
        "todo",
        "tbd",
        "changeme",
    }
)


def _is_hex40(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX40_RE.match(value))


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64_RE.match(value))


def validate_campaign_id(campaign_id: str) -> str:
    """Require an explicit, non-placeholder, path-safe campaign identifier."""
    if not isinstance(campaign_id, str):
        raise ValueError("CAMPAIGN_ID must be an explicit non-empty string")
    cleaned = campaign_id.strip()
    if not cleaned or cleaned.lower() in _PLACEHOLDER_CAMPAIGN_IDS:
        raise ValueError(
            "Set an explicit CAMPAIGN_ID (e.g. 'exp02_l4_20261227_01'); "
            "empty or placeholder campaign IDs are rejected."
        )
    if ".." in cleaned or "/" in cleaned or "\\" in cleaned or not _CAMPAIGN_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid CAMPAIGN_ID {campaign_id!r}; use 3-64 alphanumeric/._- characters."
        )
    return cleaned


def validate_seeds_selection(seeds: list[int] | tuple[int, ...]) -> list[int]:
    """Validate parameterized seed selection for Experiment 02."""
    if not seeds:
        raise ValueError("SEEDS_TO_RUN must contain at least one seed in {0, 1, 2}")
    normalized: list[int] = []
    for item in seeds:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"Seed must be an integer, got {item!r}")
        if item not in MATRIX_SEEDS:
            raise ValueError(f"Unsupported seed {item}; expected values in {MATRIX_SEEDS}")
        if item in normalized:
            raise ValueError(f"Duplicate seed {item} in SEEDS_TO_RUN")
        normalized.append(item)
    return normalized


def validate_resume_seeds(
    seeds: list[int] | tuple[int, ...],
    resume_seeds: list[int] | tuple[int, ...] = (),
) -> list[int]:
    """Validate explicit per-seed resume list against ``SEEDS_TO_RUN``."""
    validated_seeds = validate_seeds_selection(seeds)
    if not resume_seeds:
        return []
    normalized: list[int] = []
    for item in resume_seeds:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"Resume seed must be an integer, got {item!r}")
        if item not in MATRIX_SEEDS:
            raise ValueError(f"Unsupported resume seed {item}; expected values in {MATRIX_SEEDS}")
        if item in normalized:
            raise ValueError(f"Duplicate seed {item} in RESUME_SEEDS")
        if item not in validated_seeds:
            raise ValueError(
                f"Resume seed {item} is not included in SEEDS_TO_RUN={validated_seeds}"
            )
        normalized.append(item)
    return normalized


def plan_and_preflight_seeds(
    *,
    seeds: list[int] | tuple[int, ...],
    resume_seeds: list[int] | tuple[int, ...],
    persist_campaign_dir: Path,
    readonly_input_roots: tuple[Path, ...] = (),
    min_free_gib_per_seed: float = 2.5,
) -> dict[int, dict[str, Any]]:
    """Validate and preflight every assigned seed before launching any job.

    Supports mixed queues of interrupted seeds (in ``resume_seeds``, requiring
    an existing ``run_manifest.json``) and fresh seeds (not in ``resume_seeds``,
    requiring an absent or empty directory). Rejects any invalid seed assignment
    across the entire queue before any job starts.
    """
    validated_seeds = validate_seeds_selection(seeds)
    validated_resume = set(validate_resume_seeds(validated_seeds, resume_seeds))
    campaign_root = Path(persist_campaign_dir).resolve()

    # Phase 1: Fail-fast validation across ALL seeds before creating any directory or probe.
    errors: list[str] = []
    for seed in validated_seeds:
        seed_dir = (campaign_root / f"seed_{seed}").resolve()
        for ro_root in readonly_input_roots:
            ro_resolved = Path(ro_root).resolve()
            if seed_dir == ro_resolved or seed_dir.is_relative_to(ro_resolved):
                errors.append(
                    f"seed_{seed}: persistent directory overlaps read-only input {ro_resolved}"
                )
        has_manifest = (seed_dir / "run_manifest.json").is_file()
        is_non_empty = seed_dir.exists() and any(seed_dir.iterdir())

        if seed in validated_resume:
            if not has_manifest:
                if is_non_empty:
                    errors.append(
                        f"seed_{seed}: requested --resume but run_manifest.json is missing in "
                        f"non-empty directory {seed_dir}. Preserve this directory and start in "
                        "a fresh CAMPAIGN_ID."
                    )
                else:
                    errors.append(
                        f"seed_{seed}: requested --resume but no existing run_manifest.json "
                        f"was found under {seed_dir}."
                    )
        else:
            if is_non_empty:
                hint = (
                    f"add {seed} to RESUME_SEEDS to resume it"
                    if has_manifest
                    else "preserve this uninitialized directory and start in a fresh CAMPAIGN_ID"
                )
                errors.append(
                    f"seed_{seed}: fresh run requested but {seed_dir} is non-empty ({hint})."
                )

    if errors:
        raise ValueError("Invalid per-seed assignment before launch:\n  - " + "\n  - ".join(errors))

    # Phase 2: Writable storage and read-back preflight for each validated seed.
    plans: dict[int, dict[str, Any]] = {}
    for seed in validated_seeds:
        seed_dir = campaign_root / f"seed_{seed}"
        allow_resume = seed in validated_resume
        preflight = preflight_writable_session(
            persist_root=seed_dir,
            readonly_input_roots=readonly_input_roots,
            min_free_gib=min_free_gib_per_seed,
            allow_resume=allow_resume,
        )
        plans[seed] = {
            "seed": seed,
            "persist_dir": str(seed_dir),
            "resume": allow_resume,
            "preflight": preflight,
        }
    return plans


def build_runtime_assignment_guide(available_runtimes: int = 1) -> dict[str, Any]:
    """Return an explicit 1-, 2-, or 3-runtime assignment plan for Experiment 02."""
    if available_runtimes not in (1, 2, 3):
        raise ValueError("available_runtimes must be 1, 2, or 3")

    plans: dict[int, list[dict[str, Any]]] = {
        1: [
            {
                "runtime": "Runtime A (NVIDIA L4)",
                "seeds": [0, 1, 2],
                "mode": "sequential",
                "notes": (
                    "Run seed 0 first, verify durable Drive outputs, then continue "
                    "seeds 1 and 2 sequentially in the same notebook."
                ),
            }
        ],
        2: [
            {
                "runtime": "Runtime A (NVIDIA L4)",
                "seeds": [0, 2],
                "mode": "seed 0 first, then seed 2",
                "notes": (
                    "Start seed 0 alone first and verify durable Drive output before "
                    "launching Runtime B; then run seed 2."
                ),
            },
            {
                "runtime": "Runtime B (NVIDIA L4)",
                "seeds": [1],
                "mode": "independent parallel after seed 0 verification",
                "notes": "Writes exclusively to <CAMPAIGN_DIR>/seed_1.",
            },
        ],
        3: [
            {
                "runtime": "Runtime A (NVIDIA L4)",
                "seeds": [0],
                "mode": "start first & verify",
                "notes": (
                    "Verify seed 0 durable Drive output before scaling out to Runtimes B and C."
                ),
            },
            {
                "runtime": "Runtime B (NVIDIA L4)",
                "seeds": [1],
                "mode": "independent parallel",
                "notes": "Writes exclusively to <CAMPAIGN_DIR>/seed_1.",
            },
            {
                "runtime": "Runtime C (NVIDIA L4)",
                "seeds": [2],
                "mode": "independent parallel",
                "notes": "Writes exclusively to <CAMPAIGN_DIR>/seed_2.",
            },
        ],
    }

    return {
        "available_runtimes": available_runtimes,
        "assignments": plans[available_runtimes],
        "rules": [
            "Start seed 0 first and verify durable Drive output before scaling out.",
            "Do not assume three GPUs are available; fall back to 1 or 2 runtimes cleanly.",
            "Use one process per seed and one writer per private seed directory.",
            "Use explicit per-seed RESUME_SEEDS for mixed interrupted/fresh queues.",
            "Use a fresh local --out directory on every invocation, including --resume.",
            "Budget for 63 fresh jobs unless Option B reuse is independently approved.",
            "Use matching GPU hardware across runtimes; never mix hardware in unqualified timing.",
        ],
    }


def check_quota_and_storage(
    *,
    runtime_root: Path,
    persist_campaign_dir: Path,
    seeds: list[int] | tuple[int, ...],
    available_compute_units: float | None = None,
    operator_estimated_cu_per_seed: float | None = None,
    operator_estimated_minutes_per_seed: float | None = None,
    min_runtime_free_gib: float = 15.0,
    min_drive_free_gib_per_seed: float = 2.5,
) -> dict[str, Any]:
    """Check local runtime disk, Drive storage, and operator-supplied quota inputs.

    Does not fabricate unsupported Compute Unit or wall-clock duration estimates.
    Quota comparison runs only when the operator supplies both
    ``available_compute_units`` and ``operator_estimated_cu_per_seed``.
    """
    validated_seeds = validate_seeds_selection(seeds)
    for name, val in (
        ("available_compute_units", available_compute_units),
        ("operator_estimated_cu_per_seed", operator_estimated_cu_per_seed),
        ("operator_estimated_minutes_per_seed", operator_estimated_minutes_per_seed),
    ):
        if val is not None and (isinstance(val, bool) or val < 0 or not math.isfinite(val)):
            raise ValueError(f"{name} must be a non-negative finite number, got {val!r}")

    runtime_probe = Path(runtime_root).resolve()
    while not runtime_probe.exists() and runtime_probe.parent != runtime_probe:
        runtime_probe = runtime_probe.parent

    drive_probe = Path(persist_campaign_dir).resolve()
    while not drive_probe.exists() and drive_probe.parent != drive_probe:
        drive_probe = drive_probe.parent

    runtime_free_gib = shutil.disk_usage(runtime_probe).free / (1024**3)
    drive_free_gib = shutil.disk_usage(drive_probe).free / (1024**3)
    required_drive_gib = min_drive_free_gib_per_seed * len(validated_seeds)

    estimated_cu_total = (
        round(operator_estimated_cu_per_seed * len(validated_seeds), 3)
        if operator_estimated_cu_per_seed is not None
        else None
    )
    estimated_minutes_total = (
        round(operator_estimated_minutes_per_seed * len(validated_seeds), 1)
        if operator_estimated_minutes_per_seed is not None
        else None
    )

    warnings: list[str] = []
    if runtime_free_gib < min_runtime_free_gib:
        warnings.append(
            f"Runtime storage low: {runtime_free_gib:.2f} GiB < {min_runtime_free_gib:.2f} GiB"
        )
    if drive_free_gib < required_drive_gib:
        warnings.append(
            f"Persistent storage low: {drive_free_gib:.2f} GiB < {required_drive_gib:.2f} GiB "
            f"for {len(validated_seeds)} seed(s)"
        )

    if available_compute_units is None or estimated_cu_total is None:
        quota_status = "operator_input_required"
    elif available_compute_units < estimated_cu_total:
        quota_status = "insufficient"
        warnings.append(
            f"Available Compute Units ({available_compute_units:.2f}) below operator-supplied "
            f"estimate ({estimated_cu_total:.2f} CU for {len(validated_seeds)} seed(s))."
        )
    else:
        quota_status = "sufficient"

    return {
        "seeds": validated_seeds,
        "planned_fresh_jobs_upper_bound": EXPECTED_JOBS_PER_SEED * len(validated_seeds),
        "runtime_free_gib": round(runtime_free_gib, 3),
        "min_runtime_free_gib": min_runtime_free_gib,
        "drive_free_gib": round(drive_free_gib, 3),
        "required_drive_gib": round(required_drive_gib, 3),
        "available_compute_units": available_compute_units,
        "operator_estimated_cu_per_seed": operator_estimated_cu_per_seed,
        "operator_estimated_cu_total": estimated_cu_total,
        "operator_estimated_minutes_per_seed": operator_estimated_minutes_per_seed,
        "operator_estimated_minutes_total": estimated_minutes_total,
        "estimate_source": (
            "operator_supplied"
            if (estimated_cu_total is not None or estimated_minutes_total is not None)
            else "not_supplied"
        ),
        "quota_status": quota_status,
        "storage_ok": runtime_free_gib >= min_runtime_free_gib
        and drive_free_gib >= required_drive_gib,
        "warnings": warnings,
    }


def _expected_candidate_dir_names(seeds: list[int]) -> set[str]:
    names: set[str] = set()
    for seed in seeds:
        names.add(f"original_s{seed}")
        for target in MATRIX_TARGETS:
            names.add(f"retrain_{target}_s{seed}")
    if 0 in seeds:
        names.update(KNOWN_LOOSE_SEED0_CANDIDATES)
    return names


def stage_optional_baseline_candidates(
    *,
    source_roots: list[Path] | tuple[Path, ...],
    dest_baseline_root: Path,
    seeds: list[int] | tuple[int, ...],
) -> dict[str, Any]:
    """Copy optional read-only baseline candidate folders to local ``/content`` storage.

    Preserves exact filenames and bytes with SHA-256 read-back verification.
    Does not grant Option B reuse credit; ``scripts/run_matrix.py`` owns the
    authoritative reuse audit.
    """
    validated_seeds = validate_seeds_selection(seeds)
    allowed_names = _expected_candidate_dir_names(validated_seeds)
    dest_root = Path(dest_baseline_root).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    staged: list[dict[str, Any]] = []
    skipped_unrecognized: list[str] = []
    missing_roots: list[str] = []

    for raw_root in source_roots:
        src_root = Path(raw_root).resolve()
        if not src_root.is_dir():
            missing_roots.append(str(src_root))
            continue
        for child in sorted(src_root.iterdir()):
            if not child.is_dir():
                continue
            if child.name not in allowed_names:
                skipped_unrecognized.append(child.name)
                continue
            dest_dir = dest_root / child.name
            if dest_dir.exists():
                raise FileExistsError(
                    f"Duplicate baseline candidate folder detected while staging: {child.name}"
                )
            dest_dir.mkdir(parents=True, exist_ok=False)
            copied_files: dict[str, str] = {}
            for src_file in sorted(child.iterdir()):
                if not src_file.is_file():
                    continue
                src_digest = sha256_file(src_file)
                dst_file = dest_dir / src_file.name
                shutil.copy2(src_file, dst_file)
                dst_digest = sha256_file(dst_file)
                if dst_digest != src_digest:
                    raise RuntimeError(
                        f"SHA-256 read-back mismatch while staging {child.name}/{src_file.name}"
                    )
                copied_files[src_file.name] = dst_digest
            missing_evidence = [
                fname for fname in BASELINE_CANDIDATE_FILES if fname not in copied_files
            ]
            staged.append(
                {
                    "candidate_dir": child.name,
                    "staged_path": str(dest_dir),
                    "files": copied_files,
                    "missing_option_b_files": missing_evidence,
                    "reuse_credit_granted": False,
                }
            )

    return {
        "dest_baseline_root": str(dest_root),
        "seeds": validated_seeds,
        "staged_count": len(staged),
        "staged_candidates": staged,
        "skipped_unrecognized": skipped_unrecognized,
        "missing_source_roots": missing_roots,
        "note": (
            "Staging preserves bytes only and grants zero automatic reuse credit; "
            "scripts/run_matrix.py performs the authoritative Option B audit."
        ),
    }


def build_matrix_runner_command(
    *,
    python_executable: str,
    script_path: Path,
    seed: int,
    expected_commit: str,
    out_dir: Path,
    persist_root: Path,
    baseline_root: Path | None = None,
    execute: bool = False,
    confirm_execute: bool = False,
    resume: bool = False,
) -> list[str]:
    """Build the shared Sprint 5 CLI command for ``scripts/run_matrix.py``.

    Defaults to read-only plan mode (omitting ``--execute``). Executing real
    runs requires both ``execute=True`` and ``confirm_execute=True``.
    """
    validate_seeds_selection([seed])
    if not _is_hex40(expected_commit):
        raise ValueError(
            f"expected_commit must be a lowercase 40-char Git SHA, got {expected_commit!r}"
        )
    if execute and not confirm_execute:
        raise RuntimeError(
            "Matrix execution requires explicit execute=True AND confirm_execute=True gates"
        )

    out_path = Path(out_dir).resolve()
    persist_path = Path(persist_root).resolve()
    if (
        out_path == persist_path
        or out_path.is_relative_to(persist_path)
        or persist_path.is_relative_to(out_path)
    ):
        raise ValueError("Local --out and --persist-root must be strictly disjoint")
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"Fresh local --out directory is mandatory even on resume: {out_path}"
        )

    cmd = [
        python_executable,
        str(script_path),
        "--seed",
        str(seed),
        "--expected-commit",
        expected_commit,
        "--out",
        str(out_path),
        "--persist-root",
        str(persist_path),
    ]
    if baseline_root is not None:
        cmd.extend(["--baseline-root", str(Path(baseline_root).resolve())])
    if execute:
        cmd.append("--execute")
    if resume:
        cmd.append("--resume")
    return cmd


def _expected_seed_job_names(seed: int) -> set[str]:
    jobs = {f"original_s{seed}"}
    for target in MATRIX_TARGETS:
        for method in ("retrain", "fine_tuning", "rl", "salun"):
            jobs.add(f"{method}_{target}_s{seed}")
    return jobs


def _expected_job_for_row(seed: int, target: str, method: str) -> str:
    return f"original_s{seed}" if method == "original" else f"{method}_{target}_s{seed}"


def _verify_canonical_manifest(manifest_path: Path) -> dict[str, Any]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Manifest must be a JSON object: {manifest_path}")
    recorded = raw.get("manifest_sha256")
    if not _is_hex64(recorded):
        raise ValueError(f"Missing or invalid manifest_sha256 in {manifest_path}")
    body = {k: v for k, v in raw.items() if k != "manifest_sha256"}
    computed = sha256(canonical_json_bytes(body)).hexdigest()
    if computed != recorded:
        raise ValueError(
            f"Corrupt run_manifest.json checksum in {manifest_path}: "
            f"observed={computed} recorded={recorded}"
        )
    return raw


def _parse_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    parsed = float(text)
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite numeric value: {value!r}")
    return parsed


def _parse_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return int(text)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no", ""):
        return False
    raise ValueError(f"Invalid boolean cell value: {value!r}")


def _mean_and_sample_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean_val = statistics.fmean(values)
    std_val = statistics.stdev(values) if len(values) >= 2 else None
    return mean_val, std_val


def _fmt_float(value: float | None, digits: int = 6) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def load_and_audit_seed(
    seed_dir: Path,
    expected_seed: int,
    *,
    expected_commit: str | None = None,
    expected_experiment: str = EXPECTED_EXPERIMENT_ID,
    expected_split_sha256: str | None = None,
    expected_config_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Load, verify, and strictly audit one per-seed Experiment 02 directory."""
    seed_root = Path(seed_dir).resolve()
    manifest_path = seed_root / "run_manifest.json"
    csv_path = seed_root / "reports" / "validation_summary.csv"
    events_path = seed_root / "reports" / "events.jsonl"

    if expected_commit is not None and not _is_hex40(expected_commit):
        raise ValueError(
            f"expected_commit must be a lowercase 40-char SHA, got {expected_commit!r}"
        )

    issues: list[str] = []
    if not seed_root.is_dir() or not manifest_path.is_file():
        return {
            "seed": expected_seed,
            "seed_dir": str(seed_root),
            "present": False,
            "manifest_valid": False,
            "status": "missing",
            "is_complete": False,
            "commit_sha": None,
            "experiment": None,
            "split_sha256": None,
            "config_hashes": None,
            "row_count": 0,
            "rows": [],
            "unique_runs": [],
            "missing_keys": [
                (expected_seed, t, m) for t in MATRIX_TARGETS for m in MATRIX_METHODS
            ],
            "duplicate_keys": [],
            "unexpected_keys": [],
            "distinct_gpus": [],
            "timing": {},
            "issues": [f"Seed {expected_seed} directory or run_manifest.json is missing."],
        }

    try:
        manifest = _verify_canonical_manifest(manifest_path)
    except Exception as exc:
        return {
            "seed": expected_seed,
            "seed_dir": str(seed_root),
            "present": True,
            "manifest_valid": False,
            "status": "corrupt",
            "is_complete": False,
            "commit_sha": None,
            "experiment": None,
            "split_sha256": None,
            "config_hashes": None,
            "row_count": 0,
            "rows": [],
            "unique_runs": [],
            "missing_keys": [
                (expected_seed, t, m) for t in MATRIX_TARGETS for m in MATRIX_METHODS
            ],
            "duplicate_keys": [],
            "unexpected_keys": [],
            "distinct_gpus": [],
            "timing": {},
            "issues": [str(exc)],
        }

    # 1. Manifest identity, revision, experiment, split, and configuration hashes.
    manifest_seed = manifest.get("seed")
    if manifest_seed != expected_seed:
        issues.append(
            f"Manifest seed {manifest_seed!r} does not match expected seed {expected_seed}"
        )

    experiment = manifest.get("experiment")
    if experiment != expected_experiment:
        issues.append(
            f"Seed {expected_seed} manifest experiment {experiment!r} != {expected_experiment!r}."
        )

    commit_sha = manifest.get("commit_sha")
    if not _is_hex40(commit_sha):
        issues.append(f"Seed {expected_seed} manifest missing valid 40-char commit_sha.")
    elif expected_commit is not None and commit_sha != expected_commit:
        issues.append(
            f"Seed {expected_seed} commit_sha {commit_sha} != expected {expected_commit}."
        )

    split_sha256 = manifest.get("split_sha256")
    if not _is_hex64(split_sha256):
        issues.append(f"Seed {expected_seed} manifest missing valid 64-char split_sha256.")
    elif expected_split_sha256 is not None and split_sha256 != expected_split_sha256:
        issues.append(
            f"Seed {expected_seed} split_sha256 {split_sha256} != expected {expected_split_sha256}."
        )

    config_hashes = manifest.get("config_hashes")
    if not isinstance(config_hashes, dict) or not config_hashes:
        issues.append(f"Seed {expected_seed} manifest missing config_hashes.")
    else:
        missing_cfg = [k for k in REQUIRED_CONFIG_HASH_KEYS if k not in config_hashes]
        invalid_cfg = [k for k, v in config_hashes.items() if not _is_hex64(v)]
        if missing_cfg:
            issues.append(f"Seed {expected_seed} config_hashes missing keys: {missing_cfg}.")
        if invalid_cfg:
            issues.append(
                f"Seed {expected_seed} config_hashes has invalid digests for: {invalid_cfg}."
            )
        if expected_config_hashes is not None and config_hashes != expected_config_hashes:
            issues.append(f"Seed {expected_seed} config_hashes do not match expected hashes.")

    manifest_targets = manifest.get("targets")
    if manifest_targets != list(MATRIX_TARGETS):
        issues.append(
            f"Seed {expected_seed} targets {manifest_targets!r} != {list(MATRIX_TARGETS)!r}."
        )

    status = str(manifest.get("status", "unknown"))
    if status != "complete":
        issues.append(f"Seed {expected_seed} manifest status is {status!r} (expected 'complete').")

    # 2. Required CSV and events SHA-256 digests (missing digests are hard failures).
    expected_csv_sha = manifest.get("validation_summary_sha256")
    if not _is_hex64(expected_csv_sha):
        issues.append(f"Seed {expected_seed} manifest missing valid validation_summary_sha256.")
    if not csv_path.is_file():
        issues.append(f"Missing reports/validation_summary.csv for seed {expected_seed}.")
    elif _is_hex64(expected_csv_sha):
        obs_csv_sha = sha256_file(csv_path)
        if obs_csv_sha != expected_csv_sha:
            issues.append(
                f"Seed {expected_seed} validation_summary.csv SHA-256 mismatch: "
                f"observed={obs_csv_sha} recorded={expected_csv_sha}"
            )

    expected_events_sha = manifest.get("events_sha256")
    if not _is_hex64(expected_events_sha):
        issues.append(f"Seed {expected_seed} manifest missing valid events_sha256.")
    if not events_path.is_file():
        issues.append(f"Missing reports/events.jsonl for seed {expected_seed}.")
    elif _is_hex64(expected_events_sha):
        obs_events_sha = sha256_file(events_path)
        if obs_events_sha != expected_events_sha:
            issues.append(
                f"Seed {expected_seed} events.jsonl SHA-256 mismatch: "
                f"observed={obs_events_sha} recorded={expected_events_sha}"
            )

    # 3. Validate 21 expected jobs and completed run_ids in manifest.
    expected_jobs = _expected_seed_job_names(expected_seed)
    manifest_jobs = manifest.get("jobs")
    if not isinstance(manifest_jobs, dict) or set(manifest_jobs.keys()) != expected_jobs:
        issues.append(
            f"Seed {expected_seed} manifest jobs do not match the {EXPECTED_JOBS_PER_SEED} "
            "expected logical jobs."
        )

    manifest_runs = manifest.get("runs")
    completed_job_to_run_id: dict[str, str] = {}
    seen_manifest_run_ids: set[str] = set()
    if not isinstance(manifest_runs, list):
        issues.append(f"Seed {expected_seed} manifest runs must be a list.")
    else:
        for entry in manifest_runs:
            if not isinstance(entry, dict):
                issues.append(f"Seed {expected_seed} manifest contains non-dict run entry.")
                continue
            job_name = entry.get("job")
            run_id = entry.get("run_id")
            run_status = entry.get("status")
            if job_name not in expected_jobs:
                issues.append(f"Seed {expected_seed} manifest run has unexpected job {job_name!r}.")
                continue
            if run_status != "complete":
                issues.append(
                    f"Seed {expected_seed} manifest run {job_name} has status {run_status!r}."
                )
                continue
            if not isinstance(run_id, str) or not run_id.strip():
                issues.append(f"Seed {expected_seed} manifest run {job_name} missing run_id.")
                continue
            if job_name in completed_job_to_run_id:
                issues.append(
                    f"Seed {expected_seed} duplicate completed job in manifest: {job_name}"
                )
                continue
            if run_id in seen_manifest_run_ids:
                issues.append(f"Seed {expected_seed} duplicate run_id in manifest: {run_id}")
                continue
            completed_job_to_run_id[job_name] = run_id.strip()
            seen_manifest_run_ids.add(run_id.strip())

        if set(completed_job_to_run_id.keys()) != expected_jobs:
            missing_jobs = sorted(expected_jobs - set(completed_job_to_run_id.keys()))
            issues.append(
                f"Seed {expected_seed} manifest has {len(completed_job_to_run_id)}/"
                f"{EXPECTED_JOBS_PER_SEED} completed jobs (missing: {missing_jobs[:5]})."
            )

    # 4. Parse CSV rows and enforce strict identity & run_id matching.
    parsed_rows: list[dict[str, Any]] = []
    seen_keys: dict[tuple[int, str, str], int] = defaultdict(int)
    duplicate_keys: list[tuple[int, str, str]] = []
    unexpected_keys: list[tuple[int, str, str]] = []
    expected_key_set = {
        (expected_seed, target, method)
        for target in MATRIX_TARGETS
        for method in MATRIX_METHODS
    }

    if csv_path.is_file():
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                fieldnames = tuple(reader.fieldnames or ())
                missing_cols = [col for col in SHARED_SEED_CSV_COLUMNS if col not in fieldnames]
                if missing_cols:
                    issues.append(
                        f"Seed {expected_seed} validation_summary.csv missing columns: "
                        f"{missing_cols}"
                    )
                else:
                    for raw_row in reader:
                        row_seed = _parse_optional_int(raw_row.get("seed"))
                        target = str(raw_row.get("target", "")).strip()
                        method = str(raw_row.get("method", "")).strip()
                        key = (row_seed if row_seed is not None else -1, target, method)
                        seen_keys[key] += 1
                        if seen_keys[key] > 1:
                            duplicate_keys.append(key)
                            continue
                        if key not in expected_key_set:
                            unexpected_keys.append(key)
                            continue

                        run_id = str(raw_row.get("run_id", "")).strip()
                        expected_job = _expected_job_for_row(expected_seed, target, method)
                        if not run_id:
                            issues.append(
                                f"Seed {expected_seed} row ({target}, {method}) missing run_id."
                            )
                        elif expected_job not in completed_job_to_run_id:
                            issues.append(
                                f"Seed {expected_seed} CSV row ({target}, {method}) has no "
                                f"matching completed job {expected_job} in manifest."
                            )
                        elif run_id != completed_job_to_run_id[expected_job]:
                            issues.append(
                                f"Seed {expected_seed} CSV row ({target}, {method}) run_id "
                                f"{run_id!r} != manifest completed run_id "
                                f"{completed_job_to_run_id[expected_job]!r}."
                            )

                        reused = _parse_bool(raw_row.get("reused"))
                        compute_s = _parse_optional_float(raw_row.get("compute_seconds"))
                        mask_s = _parse_optional_float(raw_row.get("mask_seconds"))
                        elapsed_s = _parse_optional_float(raw_row.get("elapsed_seconds"))

                        if "new_compute_seconds" in fieldnames:
                            new_compute_s = _parse_optional_float(
                                raw_row.get("new_compute_seconds")
                            )
                        else:
                            new_compute_s = 0.0 if reused else compute_s

                        if "new_elapsed_seconds" in fieldnames:
                            new_elapsed_s = _parse_optional_float(
                                raw_row.get("new_elapsed_seconds")
                            )
                        else:
                            new_elapsed_s = 0.0 if reused else elapsed_s

                        agreement = _parse_optional_float(raw_row.get("agreement"))
                        if method == "retrain" and agreement is not None:
                            issues.append(
                                f"Seed {expected_seed} {target} retrain row has "
                                "non-empty agreement."
                            )

                        parsed_rows.append(
                            {
                                "seed": row_seed,
                                "target": target,
                                "method": method,
                                "n_retain": _parse_optional_int(raw_row.get("n_retain")),
                                "n_forget": _parse_optional_int(raw_row.get("n_forget")),
                                "macro_f1": _parse_optional_float(raw_row.get("macro_f1")),
                                "target_rate": _parse_optional_float(raw_row.get("target_rate")),
                                "reject_rate": _parse_optional_float(raw_row.get("reject_rate")),
                                "other_share": _parse_optional_float(raw_row.get("other_share")),
                                "agreement": agreement,
                                "compute_seconds": compute_s,
                                "mask_seconds": mask_s,
                                "elapsed_seconds": elapsed_s,
                                "new_compute_seconds": new_compute_s,
                                "new_elapsed_seconds": new_elapsed_s,
                                "reused": reused,
                                "run_id": run_id,
                                "gpu": str(raw_row.get("gpu", "")).strip(),
                                "timing_provenance": (
                                    "historical_reused" if reused else "new_execution"
                                ),
                                "partition": "validation",
                            }
                        )
        except Exception as exc:
            issues.append(f"Seed {expected_seed} failed to parse validation_summary.csv: {exc}")

    missing_keys = sorted(expected_key_set - set(seen_keys.keys()))
    if missing_keys:
        issues.append(f"Seed {expected_seed} missing {len(missing_keys)} validation row(s).")
    if duplicate_keys:
        issues.append(
            f"Seed {expected_seed} has {len(duplicate_keys)} duplicate validation row(s)."
        )
    if unexpected_keys:
        issues.append(
            f"Seed {expected_seed} has {len(unexpected_keys)} unexpected validation row(s)."
        )

    # 5. Enforce exact run_id cardinality: ONLY Original may repeat across the 5 targets.
    orig_rows = [r for r in parsed_rows if r["method"] == "original"]
    non_orig_rows = [r for r in parsed_rows if r["method"] != "original"]
    orig_run_ids = {r["run_id"] for r in orig_rows if r["run_id"]}
    non_orig_run_ids = [r["run_id"] for r in non_orig_rows if r["run_id"]]

    if orig_rows and len(orig_run_ids) != 1:
        issues.append(
            f"Seed {expected_seed} Original rows must share exactly 1 run_id, "
            f"found {sorted(orig_run_ids)}."
        )
    if len(non_orig_run_ids) != len(set(non_orig_run_ids)):
        issues.append(
            f"Seed {expected_seed} non-Original rows share duplicate run_id(s); "
            "only Original may repeat across targets."
        )
    if orig_run_ids.intersection(non_orig_run_ids):
        issues.append(
            f"Seed {expected_seed} Original run_id collides with a non-Original row."
        )

    # Deduplicate timing by unique run_id (Original repeats across 5 targets with one run_id).
    unique_runs: dict[str, dict[str, Any]] = {}
    for row in parsed_rows:
        rid = row["run_id"]
        if not rid:
            continue
        if rid not in unique_runs:
            unique_runs[rid] = row

    if len(parsed_rows) == EXPECTED_ROWS_PER_SEED and len(unique_runs) != EXPECTED_JOBS_PER_SEED:
        issues.append(
            f"Seed {expected_seed} has {len(unique_runs)} distinct run_ids in "
            f"{len(parsed_rows)} rows (expected {EXPECTED_JOBS_PER_SEED})."
        )

    distinct_gpus = sorted({r["gpu"] for r in unique_runs.values() if r["gpu"]})
    historical_compute = sum(
        r["compute_seconds"] or 0.0 for r in unique_runs.values() if r["reused"]
    )
    new_compute = sum(
        r["new_compute_seconds"] or 0.0 for r in unique_runs.values() if not r["reused"]
    )
    total_compute = sum(r["compute_seconds"] or 0.0 for r in unique_runs.values())
    historical_elapsed = sum(
        r["elapsed_seconds"] or 0.0 for r in unique_runs.values() if r["reused"]
    )
    new_elapsed = sum(
        r["new_elapsed_seconds"] or 0.0 for r in unique_runs.values() if not r["reused"]
    )
    total_elapsed = sum(r["elapsed_seconds"] or 0.0 for r in unique_runs.values())
    total_mask = sum(r["mask_seconds"] or 0.0 for r in unique_runs.values())

    timing = {
        "unique_run_ids": len(unique_runs),
        "reused_runs": sum(1 for r in unique_runs.values() if r["reused"]),
        "fresh_runs": sum(1 for r in unique_runs.values() if not r["reused"]),
        "total_unique_compute_seconds": round(total_compute, 6),
        "historical_compute_seconds": round(historical_compute, 6),
        "new_compute_seconds": round(new_compute, 6),
        "total_mask_seconds": round(total_mask, 6),
        "total_unique_elapsed_seconds": round(total_elapsed, 6),
        "historical_elapsed_seconds": round(historical_elapsed, 6),
        "new_elapsed_seconds": round(new_elapsed, 6),
        "gpus": distinct_gpus,
    }

    is_complete = (
        status == "complete"
        and not issues
        and len(parsed_rows) == EXPECTED_ROWS_PER_SEED
        and len(unique_runs) == EXPECTED_JOBS_PER_SEED
        and not missing_keys
        and not duplicate_keys
        and not unexpected_keys
    )

    return {
        "seed": expected_seed,
        "seed_dir": str(seed_root),
        "present": True,
        "manifest_valid": True,
        "commit_sha": commit_sha,
        "experiment": experiment,
        "split_sha256": split_sha256,
        "config_hashes": config_hashes if isinstance(config_hashes, dict) else None,
        "status": status,
        "is_complete": is_complete,
        "row_count": len(parsed_rows),
        "rows": parsed_rows,
        "unique_runs": list(unique_runs.values()),
        "missing_keys": missing_keys,
        "duplicate_keys": duplicate_keys,
        "unexpected_keys": unexpected_keys,
        "distinct_gpus": distinct_gpus,
        "timing": timing,
        "issues": issues,
    }


def audit_campaign(
    campaign_dir: Path,
    *,
    expected_commit: str,
    expected_seeds: tuple[int, ...] = MATRIX_SEEDS,
    expected_experiment: str = EXPECTED_EXPERIMENT_ID,
    expected_split_sha256: str | None = None,
    expected_config_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Audit all seed directories under an Experiment 02 campaign root.

    Requires ``expected_commit`` (reviewed 40-char SHA) and enforces identical
    experiment, split, and configuration hashes across all valid seeds.
    Excludes invalid or incomplete seeds from comparison rows and timing totals.
    """
    if not _is_hex40(expected_commit):
        raise ValueError(
            f"expected_commit must be a reviewed 40-char lowercase Git SHA, got {expected_commit!r}"
        )

    root = Path(campaign_dir).resolve()
    seed_reports: dict[int, dict[str, Any]] = {}
    all_issues: list[str] = []

    for seed in expected_seeds:
        report = load_and_audit_seed(
            root / f"seed_{seed}",
            expected_seed=seed,
            expected_commit=expected_commit,
            expected_experiment=expected_experiment,
            expected_split_sha256=expected_split_sha256,
            expected_config_hashes=expected_config_hashes,
        )
        seed_reports[seed] = report
        all_issues.extend(report["issues"])

    # Enforce cross-seed consistency of split_sha256 and config_hashes across candidate seeds.
    valid_seed_ids = [s for s in expected_seeds if seed_reports[s]["is_complete"]]
    if len(valid_seed_ids) >= 2:
        split_values = {seed_reports[s]["split_sha256"] for s in valid_seed_ids}
        if len(split_values) > 1:
            msg = f"Inconsistent split_sha256 across seeds {valid_seed_ids}: {sorted(split_values)}"
            all_issues.append(msg)
            for s in valid_seed_ids:
                seed_reports[s]["is_complete"] = False
                seed_reports[s]["issues"].append(msg)

        cfg_digests = {
            sha256(canonical_json_bytes(seed_reports[s]["config_hashes"])).hexdigest()
            for s in valid_seed_ids
        }
        if len(cfg_digests) > 1:
            msg = f"Inconsistent config_hashes across seeds {valid_seed_ids}."
            all_issues.append(msg)
            for s in valid_seed_ids:
                seed_reports[s]["is_complete"] = False
                seed_reports[s]["issues"].append(msg)

    # Exclude invalid or incomplete seeds from comparison rows and unique runs.
    complete_seeds = [s for s in expected_seeds if seed_reports[s]["is_complete"]]
    missing_seeds = [s for s in expected_seeds if not seed_reports[s]["present"]]
    excluded_seeds = [s for s in expected_seeds if s not in complete_seeds]
    incomplete_seeds = [
        s
        for s in expected_seeds
        if seed_reports[s]["present"] and not seed_reports[s]["is_complete"]
    ]

    valid_rows: list[dict[str, Any]] = []
    all_unique_runs: dict[str, dict[str, Any]] = {}
    distinct_gpus: set[str] = set()
    cross_seed_run_id_collisions: list[str] = []

    for seed in complete_seeds:
        sr = seed_reports[seed]
        valid_rows.extend(sr["rows"])
        distinct_gpus.update(sr["distinct_gpus"])
        for run in sr.get("unique_runs", []):
            rid = run["run_id"]
            if rid in all_unique_runs:
                cross_seed_run_id_collisions.append(rid)
                all_issues.append(f"Duplicate run_id across seeds: {rid}")
            else:
                all_unique_runs[rid] = run

    sorted_gpus = sorted(distinct_gpus)
    mixed_hardware = len(sorted_gpus) > 1
    if mixed_hardware:
        all_issues.append(
            f"Mixed GPU hardware detected across valid seeds: {sorted_gpus}. "
            "Do not make unqualified timing comparisons."
        )

    total_timing = {
        "unique_run_ids": len(all_unique_runs),
        "reused_runs": sum(1 for r in all_unique_runs.values() if r["reused"]),
        "fresh_runs": sum(1 for r in all_unique_runs.values() if not r["reused"]),
        "total_unique_compute_seconds": round(
            sum(r["compute_seconds"] or 0.0 for r in all_unique_runs.values()), 6
        ),
        "historical_compute_seconds": round(
            sum(r["compute_seconds"] or 0.0 for r in all_unique_runs.values() if r["reused"]), 6
        ),
        "new_compute_seconds": round(
            sum(
                r["new_compute_seconds"] or 0.0
                for r in all_unique_runs.values()
                if not r["reused"]
            ),
            6,
        ),
        "total_mask_seconds": round(
            sum(r["mask_seconds"] or 0.0 for r in all_unique_runs.values()), 6
        ),
        "total_unique_elapsed_seconds": round(
            sum(r["elapsed_seconds"] or 0.0 for r in all_unique_runs.values()), 6
        ),
        "historical_elapsed_seconds": round(
            sum(r["elapsed_seconds"] or 0.0 for r in all_unique_runs.values() if r["reused"]), 6
        ),
        "new_elapsed_seconds": round(
            sum(
                r["new_elapsed_seconds"] or 0.0
                for r in all_unique_runs.values()
                if not r["reused"]
            ),
            6,
        ),
        "gpus": sorted_gpus,
        "mixed_hardware": mixed_hardware,
    }

    expected_total_jobs = len(expected_seeds) * EXPECTED_JOBS_PER_SEED
    expected_total_rows = len(expected_seeds) * EXPECTED_ROWS_PER_SEED
    blocking_issues = [
        issue for issue in all_issues if not issue.startswith("Mixed GPU hardware detected")
    ]
    is_complete = (
        len(complete_seeds) == len(expected_seeds)
        and not excluded_seeds
        and not cross_seed_run_id_collisions
        and len(all_unique_runs) == expected_total_jobs
        and len(valid_rows) == expected_total_rows
        and not blocking_issues
    )

    return {
        "campaign_dir": str(root),
        "partition": "validation",
        "expected_commit": expected_commit,
        "expected_experiment": expected_experiment,
        "expected_seeds": list(expected_seeds),
        "complete_seeds": complete_seeds,
        "incomplete_seeds": incomplete_seeds,
        "missing_seeds": missing_seeds,
        "excluded_seeds": excluded_seeds,
        "is_complete": is_complete,
        "report_tier": "complete" if is_complete else "partial_diagnostics",
        "total_rows": len(valid_rows),
        "expected_total_rows": expected_total_rows,
        "total_unique_jobs": len(all_unique_runs),
        "expected_total_jobs": expected_total_jobs,
        "distinct_gpus": sorted_gpus,
        "mixed_hardware": mixed_hardware,
        "timing": total_timing,
        "seed_reports": seed_reports,
        "rows": sorted(
            valid_rows,
            key=lambda r: (
                r["seed"],
                MATRIX_TARGETS.index(r["target"]),
                MATRIX_METHODS.index(r["method"]),
            ),
        ),
        "unique_runs": list(all_unique_runs.values()),
        "issues": all_issues,
    }


def _aggregate_by_target(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["target"], row["method"])].append(row)

    summary_rows: list[dict[str, Any]] = []
    for target in MATRIX_TARGETS:
        for method in MATRIX_METHODS:
            items = grouped.get((target, method), [])
            if not items:
                continue
            entry: dict[str, Any] = {
                "partition": "validation",
                "target": target,
                "method": method,
                "n_seeds": len(items),
                "n_retain": items[0]["n_retain"],
                "n_forget": items[0]["n_forget"],
                "reused_count": sum(1 for r in items if r["reused"]),
                "fresh_count": sum(1 for r in items if not r["reused"]),
                "gpus": ";".join(sorted({r["gpu"] for r in items if r["gpu"]})),
            }
            for metric in METRIC_COLUMNS:
                vals = [r[metric] for r in items if r[metric] is not None]
                mean_v, std_v = _mean_and_sample_std(vals)
                entry[f"{metric}_mean"] = mean_v
                entry[f"{metric}_sd"] = std_v
            for tcol in ("compute_seconds", "new_compute_seconds", "mask_seconds"):
                vals = [r[tcol] for r in items if r[tcol] is not None]
                mean_v, std_v = _mean_and_sample_std(vals)
                entry[f"{tcol}_mean"] = mean_v
                entry[f"{tcol}_sd"] = std_v
            summary_rows.append(entry)
    return summary_rows


def _aggregate_across_seeds(
    rows: list[dict[str, Any]],
    unique_runs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate per-method metrics across valid seeds (each seed = one unit)."""
    by_method_seed: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_method_seed[(row["method"], row["seed"])].append(row)

    unique_by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in unique_runs:
        unique_by_method[run["method"]].append(run)

    summary_rows: list[dict[str, Any]] = []
    for method in MATRIX_METHODS:
        method_rows = [r for r in rows if r["method"] == method]
        if not method_rows:
            continue
        seeds_present = sorted({r["seed"] for r in method_rows})
        n_retain_vals = sorted({r["n_retain"] for r in method_rows if r["n_retain"] is not None})
        n_forget_vals = sorted({r["n_forget"] for r in method_rows if r["n_forget"] is not None})
        u_runs = unique_by_method.get(method, [])
        gpus = sorted({r["gpu"] for r in u_runs if r["gpu"]})

        entry: dict[str, Any] = {
            "partition": "validation",
            "method": method,
            "n_seeds": len(seeds_present),
            "n_target_seed_rows": len(method_rows),
            "n_retain_values": ";".join(str(v) for v in n_retain_vals),
            "n_forget_values": ";".join(str(v) for v in n_forget_vals),
            "unique_runs_total": len(u_runs),
            "unique_runs_reused": sum(1 for r in u_runs if r["reused"]),
            "unique_runs_fresh": sum(1 for r in u_runs if not r["reused"]),
            "gpus": ";".join(gpus),
            "mixed_hardware": len(gpus) > 1,
        }

        for metric in METRIC_COLUMNS:
            per_seed_means: list[float] = []
            for seed in seeds_present:
                vals = [
                    r[metric] for r in by_method_seed[(method, seed)] if r[metric] is not None
                ]
                if vals:
                    per_seed_means.append(statistics.fmean(vals))
            mean_v, std_v = _mean_and_sample_std(per_seed_means)
            entry[f"{metric}_mean"] = mean_v
            entry[f"{metric}_sd"] = std_v

        for tcol in (
            "compute_seconds",
            "new_compute_seconds",
            "mask_seconds",
            "elapsed_seconds",
            "new_elapsed_seconds",
        ):
            vals = [r[tcol] for r in u_runs if r[tcol] is not None]
            mean_v, std_v = _mean_and_sample_std(vals)
            entry[f"{tcol}_mean"] = mean_v
            entry[f"{tcol}_sd"] = std_v

        summary_rows.append(entry)
    return summary_rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            formatted = {}
            for key in fieldnames:
                val = row.get(key)
                if isinstance(val, float):
                    formatted[key] = _fmt_float(val, 6)
                elif val is None:
                    formatted[key] = ""
                else:
                    formatted[key] = val
            writer.writerow(formatted)
    return sha256_file(path)


def _sample_count_label(rows: list[dict[str, Any]]) -> str:
    retains = sorted({r["n_retain"] for r in rows if r["n_retain"] is not None})
    forgets = sorted({r["n_forget"] for r in rows if r["n_forget"] is not None})
    r_str = (
        f"{retains[0]}..{retains[-1]}"
        if len(retains) > 1
        else (str(retains[0]) if retains else "?")
    )
    f_str = (
        f"{forgets[0]}..{forgets[-1]}"
        if len(forgets) > 1
        else (str(forgets[0]) if forgets else "?")
    )
    return f"Validation only (n_retain={r_str}, n_forget={f_str})"


def _render_campaign_graphs(
    audit: dict[str, Any],
    across_seeds: list[dict[str, Any]],
    graphs_dir: Path,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    graphs_dir.mkdir(parents=True, exist_ok=True)
    rows = audit["rows"]
    if not rows:
        return []

    n_done = len(audit["complete_seeds"])
    n_exp = len(audit["expected_seeds"])
    status_tag = (
        f"COMPLETE ({n_done}/{n_exp} seeds)"
        if audit["is_complete"]
        else f"PARTIAL DIAGNOSTICS — {n_done}/{n_exp} valid complete seeds (invalid excluded)"
    )
    sample_tag = _sample_count_label(rows)
    gpu_tag = ", ".join(audit["distinct_gpus"]) if audit["distinct_gpus"] else "GPU unspecified"
    if audit["mixed_hardware"]:
        gpu_tag += " [MIXED HARDWARE — DO NOT COMPARE UNQUALIFIED]"

    colors = {
        "original": "#4c566a",
        "retrain": "#2e7d32",
        "fine_tuning": "#1565c0",
        "rl": "#ef6c00",
        "salun": "#8e24aa",
    }
    generated: list[str] = []
    seeds_present = sorted({r["seed"] for r in rows})
    row_lookup = {(r["seed"], r["target"], r["method"]): r for r in rows}

    # 1. By target & seed: Target Recognition Rate and Retained Macro-F1
    fig, axes = plt.subplots(
        2, len(seeds_present), figsize=(5.2 * len(seeds_present), 7.5), squeeze=False
    )
    for col_idx, seed in enumerate(seeds_present):
        for row_idx, (metric, ylabel) in enumerate(
            [("target_rate", "Target Recognition Rate (F)"), ("macro_f1", "Retained Macro-F1 (R)")]
        ):
            ax = axes[row_idx][col_idx]
            x_positions = list(range(len(MATRIX_TARGETS)))
            width = 0.15
            for m_idx, method in enumerate(MATRIX_METHODS):
                offsets = [x + (m_idx - 2) * width for x in x_positions]
                vals = [
                    row_lookup[(seed, t, method)][metric]
                    if (seed, t, method) in row_lookup
                    and row_lookup[(seed, t, method)][metric] is not None
                    else float("nan")
                    for t in MATRIX_TARGETS
                ]
                ax.bar(
                    offsets,
                    vals,
                    width=width,
                    label=(
                        METHOD_DISPLAY_LABELS[method]
                        if (row_idx == 0 and col_idx == 0)
                        else None
                    ),
                    color=colors[method],
                )
            ax.set_xticks(x_positions)
            ax.set_xticklabels(MATRIX_TARGETS)
            ax.set_ylim(0.0, 1.05)
            ax.set_title(f"Seed {seed} — {ylabel}")
            ax.grid(axis="y", alpha=0.3)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle(
        f"Experiment 02 — Forgetting & Retention by Target and Seed [{status_tag}]\n{sample_tag}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.92))
    p1 = graphs_dir / "by_target_seed_forgetting_retention.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    generated.append(str(p1))

    # 2. By target & seed: Rejection Rate, Other-Identity Share, Agreement with Retrain
    fig, axes = plt.subplots(
        3, len(seeds_present), figsize=(5.2 * len(seeds_present), 10.2), squeeze=False
    )
    for col_idx, seed in enumerate(seeds_present):
        for row_idx, (metric, ylabel) in enumerate(
            [
                ("reject_rate", "Rejection Rate (F)"),
                ("other_share", "Other-Identity Share (F)"),
                ("agreement", "Agreement w/ Retrain (Retrain N/A)"),
            ]
        ):
            ax = axes[row_idx][col_idx]
            x_positions = list(range(len(MATRIX_TARGETS)))
            width = 0.15
            for m_idx, method in enumerate(MATRIX_METHODS):
                offsets = [x + (m_idx - 2) * width for x in x_positions]
                vals = [
                    row_lookup[(seed, t, method)][metric]
                    if (seed, t, method) in row_lookup
                    and row_lookup[(seed, t, method)][metric] is not None
                    else float("nan")
                    for t in MATRIX_TARGETS
                ]
                ax.bar(
                    offsets,
                    vals,
                    width=width,
                    label=(
                        METHOD_DISPLAY_LABELS[method]
                        if (row_idx == 0 and col_idx == 0)
                        else None
                    ),
                    color=colors[method],
                )
            ax.set_xticks(x_positions)
            ax.set_xticklabels(MATRIX_TARGETS)
            ax.set_ylim(0.0, 1.05)
            ax.set_title(f"Seed {seed} — {ylabel}")
            ax.grid(axis="y", alpha=0.3)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle(
        f"Experiment 02 — Rejection, Other Share & Agreement [{status_tag}]\n{sample_tag}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.94))
    p2 = graphs_dir / "by_target_seed_rejection_other_agreement.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    generated.append(str(p2))

    # 3. Across-seeds mean ± sample SD (ddof=1) per method
    fig, axes = plt.subplots(1, len(METRIC_COLUMNS), figsize=(18.5, 4.8))
    method_labels = [METHOD_DISPLAY_LABELS[r["method"]] for r in across_seeds]
    method_colors = [colors[r["method"]] for r in across_seeds]
    for ax, metric in zip(axes, METRIC_COLUMNS, strict=True):
        means = [
            r[f"{metric}_mean"] if r[f"{metric}_mean"] is not None else float("nan")
            for r in across_seeds
        ]
        sds = [r[f"{metric}_sd"] if r[f"{metric}_sd"] is not None else 0.0 for r in across_seeds]
        has_sd = any(r[f"{metric}_sd"] is not None for r in across_seeds)
        x = list(range(len(across_seeds)))
        ax.bar(
            x,
            means,
            yerr=sds if has_sd else None,
            capsize=4 if has_sd else 0,
            color=method_colors,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(method_labels, rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(metric.replace("_", " ").title())
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(
        f"Experiment 02 — Across-Seeds Mean ± Sample SD (ddof=1) [{status_tag}]\n{sample_tag}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    p3 = graphs_dir / "across_seeds_metrics_mean_std.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    generated.append(str(p3))

    # 4. Timing provenance comparison (unique run_id: historical/reused vs new compute + mask)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    unique_runs = audit["unique_runs"]
    methods_in_runs = [m for m in MATRIX_METHODS if any(r["method"] == m for r in unique_runs)]
    hist_totals = []
    new_totals = []
    mask_totals = []
    for method in methods_in_runs:
        m_runs = [r for r in unique_runs if r["method"] == method]
        hist_totals.append(sum(r["compute_seconds"] or 0.0 for r in m_runs if r["reused"]))
        new_totals.append(sum(r["new_compute_seconds"] or 0.0 for r in m_runs if not r["reused"]))
        mask_totals.append(sum(r["mask_seconds"] or 0.0 for r in m_runs))

    x = list(range(len(methods_in_runs)))
    ax.bar(x, hist_totals, label="Historical / Reused Compute (s)", color="#78909c")
    ax.bar(
        x,
        new_totals,
        bottom=hist_totals,
        label="New Execution Compute (s)",
        color="#1e88e5",
    )
    ax.plot(
        x,
        mask_totals,
        marker="o",
        linestyle="--",
        color="#d81b60",
        label="SalUn Mask Time Subset (s)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_DISPLAY_LABELS[m] for m in methods_in_runs])
    ax.set_ylabel("Unique-run_id Compute Seconds")
    ax.set_title(
        f"Experiment 02 — Timing Provenance (Unique run_id Only) [{status_tag}]\nGPU(s): {gpu_tag}",
        fontsize=10,
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p4 = graphs_dir / "timing_provenance_comparison.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    generated.append(str(p4))

    return generated


def generate_campaign_reports(
    *,
    campaign_dir: Path,
    expected_commit: str,
    reports_dir: Path | None = None,
    expected_seeds: tuple[int, ...] = MATRIX_SEEDS,
    expected_experiment: str = EXPECTED_EXPERIMENT_ID,
    expected_split_sha256: str | None = None,
    expected_config_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Audit per-seed outputs and write complete reports or separate partial diagnostics.

    Complete reports (63 unique jobs, 75 validation rows, all seeds valid and
    consistent) are written under ``<reports_dir>/complete/``.
    Incomplete or partially valid campaigns are written strictly under
    ``<reports_dir>/partial_diagnostics/`` with invalid seeds excluded from
    comparisons, never creating or overwriting ``complete/``.
    """
    campaign_root = Path(campaign_dir).resolve()
    base_reports_dir = (
        Path(reports_dir).resolve()
        if reports_dir is not None
        else campaign_root / "coordinator_reports"
    )
    base_reports_dir.mkdir(parents=True, exist_ok=True)

    audit = audit_campaign(
        campaign_root,
        expected_commit=expected_commit,
        expected_seeds=expected_seeds,
        expected_experiment=expected_experiment,
        expected_split_sha256=expected_split_sha256,
        expected_config_hashes=expected_config_hashes,
    )
    tier_dir = base_reports_dir / audit["report_tier"]
    tier_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir = tier_dir / "graphs"

    by_target = _aggregate_by_target(audit["rows"])
    across_seeds = _aggregate_across_seeds(audit["rows"], audit["unique_runs"])

    by_target_seed_fields = [
        "partition",
        *SHARED_SEED_CSV_COLUMNS,
        *SOL_EXTRA_CSV_COLUMNS,
        "timing_provenance",
    ]
    by_target_seed_csv = tier_dir / "validation_by_target_seed.csv"
    _write_csv(by_target_seed_csv, by_target_seed_fields, audit["rows"])

    by_target_fields = [
        "partition",
        "target",
        "method",
        "n_seeds",
        "n_retain",
        "n_forget",
        "reused_count",
        "fresh_count",
        "gpus",
        *[f"{m}_{stat}" for m in METRIC_COLUMNS for stat in ("mean", "sd")],
        "compute_seconds_mean",
        "compute_seconds_sd",
        "new_compute_seconds_mean",
        "new_compute_seconds_sd",
        "mask_seconds_mean",
        "mask_seconds_sd",
    ]
    by_target_csv = tier_dir / "validation_by_target_summary.csv"
    _write_csv(by_target_csv, by_target_fields, by_target)

    across_seeds_fields = [
        "partition",
        "method",
        "n_seeds",
        "n_target_seed_rows",
        "n_retain_values",
        "n_forget_values",
        "unique_runs_total",
        "unique_runs_reused",
        "unique_runs_fresh",
        "gpus",
        "mixed_hardware",
        *[f"{m}_{stat}" for m in METRIC_COLUMNS for stat in ("mean", "sd")],
        "compute_seconds_mean",
        "compute_seconds_sd",
        "new_compute_seconds_mean",
        "new_compute_seconds_sd",
        "mask_seconds_mean",
        "mask_seconds_sd",
        "elapsed_seconds_mean",
        "elapsed_seconds_sd",
        "new_elapsed_seconds_mean",
        "new_elapsed_seconds_sd",
    ]
    across_seeds_csv = tier_dir / "validation_across_seeds_summary.csv"
    _write_csv(across_seeds_csv, across_seeds_fields, across_seeds)

    timing_rows: list[dict[str, Any]] = []
    for seed in audit["complete_seeds"]:
        sr = audit["seed_reports"][seed]
        timing_rows.append(
            {
                "scope": f"seed_{seed}",
                "is_complete": sr["is_complete"],
                "gpus": ";".join(sr["timing"].get("gpus", [])),
                "mixed_hardware": len(sr["timing"].get("gpus", [])) > 1,
                **{k: v for k, v in sr["timing"].items() if k != "gpus"},
            }
        )
    timing_rows.append(
        {
            "scope": "campaign_total_valid_only",
            "is_complete": audit["is_complete"],
            "gpus": ";".join(audit["timing"]["gpus"]),
            "mixed_hardware": audit["timing"]["mixed_hardware"],
            **{
                k: v
                for k, v in audit["timing"].items()
                if k not in ("gpus", "mixed_hardware")
            },
        }
    )
    timing_fields = [
        "scope",
        "is_complete",
        "unique_run_ids",
        "reused_runs",
        "fresh_runs",
        "total_unique_compute_seconds",
        "historical_compute_seconds",
        "new_compute_seconds",
        "total_mask_seconds",
        "total_unique_elapsed_seconds",
        "historical_elapsed_seconds",
        "new_elapsed_seconds",
        "gpus",
        "mixed_hardware",
    ]
    timing_csv = tier_dir / "timing_provenance_summary.csv"
    _write_csv(timing_csv, timing_fields, timing_rows)

    generated_graphs = _render_campaign_graphs(audit, across_seeds, graphs_dir)

    summary_payload = {
        "partition": "validation",
        "report_tier": audit["report_tier"],
        "output_dir": str(tier_dir),
        "campaign_dir": audit["campaign_dir"],
        "expected_commit": audit["expected_commit"],
        "expected_experiment": audit["expected_experiment"],
        "is_complete": audit["is_complete"],
        "expected_seeds": audit["expected_seeds"],
        "complete_seeds": audit["complete_seeds"],
        "incomplete_seeds": audit["incomplete_seeds"],
        "missing_seeds": audit["missing_seeds"],
        "excluded_seeds": audit["excluded_seeds"],
        "total_rows": audit["total_rows"],
        "expected_total_rows": audit["expected_total_rows"],
        "total_unique_jobs": audit["total_unique_jobs"],
        "expected_total_jobs": audit["expected_total_jobs"],
        "distinct_gpus": audit["distinct_gpus"],
        "mixed_hardware": audit["mixed_hardware"],
        "timing": audit["timing"],
        "issues": audit["issues"],
        "seed_status": {
            str(s): {
                "present": sr["present"],
                "manifest_valid": sr["manifest_valid"],
                "commit_sha": sr.get("commit_sha"),
                "experiment": sr.get("experiment"),
                "split_sha256": sr.get("split_sha256"),
                "status": sr["status"],
                "is_complete": sr["is_complete"],
                "included_in_comparisons": s in audit["complete_seeds"],
                "row_count": sr.get("row_count", 0),
                "unique_run_count": len(sr.get("unique_runs", [])),
                "missing_count": len(sr["missing_keys"]),
                "duplicate_count": len(sr["duplicate_keys"]),
                "issues": sr["issues"],
            }
            for s, sr in audit["seed_reports"].items()
        },
        "across_seeds_summary": across_seeds,
        "generated_files": {
            "validation_by_target_seed_csv": str(by_target_seed_csv),
            "validation_by_target_summary_csv": str(by_target_csv),
            "validation_across_seeds_summary_csv": str(across_seeds_csv),
            "timing_provenance_summary_csv": str(timing_csv),
            "graphs": generated_graphs,
        },
    }
    summary_json = tier_dir / "coordinator_summary.json"
    summary_json.write_text(
        json.dumps(summary_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return {
        "reports_dir": str(base_reports_dir),
        "output_dir": str(tier_dir),
        "report_tier": audit["report_tier"],
        "coordinator_summary_json": str(summary_json),
        "validation_by_target_seed_csv": str(by_target_seed_csv),
        "validation_by_target_summary_csv": str(by_target_csv),
        "validation_across_seeds_summary_csv": str(across_seeds_csv),
        "timing_provenance_summary_csv": str(timing_csv),
        "generated_graphs": generated_graphs,
        "summary": summary_payload,
    }


def format_campaign_summary(report: dict[str, Any]) -> str:
    """Format a concise formal-English text summary of Experiment 02 validation results."""
    summary = report["summary"] if "summary" in report else report
    status = "COMPLETE" if summary["is_complete"] else "PARTIAL DIAGNOSTICS (INCOMPLETE)"
    lines = [
        "=" * 78,
        f"EXPERIMENT 02 VALIDATION COORDINATOR REPORT — {status}",
        "Partition: VALIDATION ONLY (No test or probe partition access)",
        f"Report tier: {summary['report_tier']} | Output dir: {summary['output_dir']}",
        "=" * 78,
        f"Expected commit:  {summary['expected_commit']}",
        f"Seeds complete:   {summary['complete_seeds']} / {summary['expected_seeds']}",
        f"Seeds excluded:   {summary['excluded_seeds']} "
        f"(incomplete={summary['incomplete_seeds']}, missing={summary['missing_seeds']})",
        f"Valid jobs/rows:  {summary['total_unique_jobs']}/{summary['expected_total_jobs']} jobs | "
        f"{summary['total_rows']}/{summary['expected_total_rows']} rows",
        f"GPU hardware:     {summary['distinct_gpus'] or ['none']} "
        f"(mixed_hardware={summary['mixed_hardware']})",
    ]
    timing = summary["timing"]
    lines.append(
        "Timing (unique run_id, valid seeds only): "
        f"runs={timing['unique_run_ids']} (reused={timing['reused_runs']}, "
        f"fresh={timing['fresh_runs']}) | "
        f"total_compute={timing['total_unique_compute_seconds']:.2f}s "
        f"(historical={timing['historical_compute_seconds']:.2f}s, "
        f"new={timing['new_compute_seconds']:.2f}s, "
        f"salun_mask={timing['total_mask_seconds']:.2f}s)"
    )

    if summary["issues"]:
        lines.append("\nAudit Warnings / Integrity Flags:")
        for issue in summary["issues"]:
            lines.append(f"  - {issue}")

    across = summary.get("across_seeds_summary", [])
    if across:
        lines.append("\nAcross-Seeds Validation Means ± Sample SD (ddof=1, valid seeds only):")
        for row in across:
            label = METHOD_DISPLAY_LABELS.get(row["method"], row["method"])
            f1 = _fmt_float(row.get("macro_f1_mean"), 4)
            f1_sd = _fmt_float(row.get("macro_f1_sd"), 4) or "n/a"
            tr = _fmt_float(row.get("target_rate_mean"), 4)
            tr_sd = _fmt_float(row.get("target_rate_sd"), 4) or "n/a"
            rr = _fmt_float(row.get("reject_rate_mean"), 4)
            ag = _fmt_float(row.get("agreement_mean"), 4) or "n/a"
            lines.append(
                f"  - {label:16s} (n_seeds={row['n_seeds']}): "
                f"macro_f1={f1}±{f1_sd} | target_rate={tr}±{tr_sd} | "
                f"reject_rate={rr} | agreement={ag}"
            )
    return "\n".join(lines)
