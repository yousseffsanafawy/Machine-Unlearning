"""Phase 3 final evaluation Colab staging, integrity auditing, and report builder.

This module supports ``notebooks/final_evaluation_colab.ipynb`` and
``scripts/build_report.py`` under the Phase 3 / Sprint 1 Shared Interface v1
and Architect correction decisions. It never runs model inference, never
accesses raw datasets or test/probe images, and never duplicates Sol 6.2's
evaluation or metric algorithms.
"""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
import statistics
import subprocess
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Any

from forget_me.colab_tuning import preflight_writable_session
from forget_me.utils.hashing import canonical_json_bytes, sha256_file

SCHEMA_VERSION = 1
IMMUTABLE_TRAINING_COMMIT = "e99e993b4a5fec759bf3af3d65cc3c7362fd6aca"
IMMUTABLE_TRAINING_CAMPAIGN_ID = "exp02_e99e993_20261227_01"
TRUSTED_TRAINING_MANIFEST_SHA256: dict[int, str] = {
    0: "9f9a6f9fedae8247fd08fef150dc35fe3884e355029961c7a6d7c8bd0a7de891",
    1: "356277180e1dcd4033d2814c4f8ca0382e3fc765c393ae75643880e53445ae89",
    2: "0cb6f1ba38a8b334a82101d755561dcd83070ea3416c4e6886bcd6281895e7a7",
}

FINAL_SEEDS: tuple[int, ...] = (0, 1, 2)
FINAL_TARGETS: tuple[str, ...] = ("P25", "P21", "P24", "P05", "P58")
FINAL_METHODS: tuple[str, ...] = ("original", "retrain", "fine_tuning", "rl", "salun")
EXPECTED_CLASS_IDS: tuple[str, ...] = tuple(f"P{i:02d}" for i in range(62))
EXPECTED_PARTITIONS: tuple[str, ...] = ("train", "val", "probe", "test")

METHOD_DISPLAY_LABELS: dict[str, str] = {
    "original": "Original",
    "retrain": "Retrain (ref)",
    "fine_tuning": "Fine-tuning",
    "rl": "Random Labeling",
    "salun": "SalUn (50%)",
}

EXPECTED_RUNS_PER_SEED = 21
EXPECTED_ROWS_PER_SEED = 25
EXPECTED_TOTAL_RUNS = 63
EXPECTED_TOTAL_ROWS = 75
EXPECTED_POOLED_MIA_PER_SEED = 5
EXPECTED_POOLED_MIA_TOTAL = 15

REQUIRED_MANIFEST_KEYS: tuple[str, ...] = (
    "schema_version",
    "campaign_id",
    "eval_campaign_id",
    "seed",
    "training_commit",
    "eval_commit",
    "split_sha256",
    "config_hashes",
    "status",
    "runs",
    "pooled_mia_sha256",
    "manifest_sha256",
)
REQUIRED_RUN_ENTRY_KEYS: tuple[str, ...] = (
    "run_id",
    "method",
    "checkpoint_sha256",
    "metrics_path",
    "metrics_sha256",
    "status",
)
REQUIRED_TIMING_KEYS: tuple[str, ...] = (
    "compute_seconds",
    "mask_seconds",
    "elapsed_seconds",
    "evaluation_seconds",
)
REQUIRED_ROW_KEYS: tuple[str, ...] = (
    "target",
    "partition",
    "n_retain",
    "n_forget",
    "threshold",
    "target_rate",
    "reject_rate",
    "other_share",
    "accuracy",
    "macro_accuracy",
    "macro_f1",
    "retain_reject_rate",
    "per_identity_accuracy",
    "confusion_matrix",
    "class_ids",
    "retained_agreement",
    "linear_cka",
    "probe_roc_auc",
    "probe_balanced_accuracy",
    "mia_roc_auc",
    "mia_balanced_accuracy",
    "mia_advantage",
    "counts",
    "diagnostics",
    "unavailable_reasons",
)
UNIT_INTERVAL_METRICS: tuple[str, ...] = (
    "threshold",
    "target_rate",
    "reject_rate",
    "other_share",
    "accuracy",
    "macro_accuracy",
    "macro_f1",
    "retain_reject_rate",
    "retained_agreement",
    "linear_cka",
    "probe_roc_auc",
    "probe_balanced_accuracy",
    "mia_roc_auc",
    "mia_balanced_accuracy",
)
SIGNED_INTERVAL_METRICS: tuple[str, ...] = ("mia_advantage",)
SCALAR_METRICS: tuple[str, ...] = (*UNIT_INTERVAL_METRICS, *SIGNED_INTERVAL_METRICS)
REFERENCE_DIFF_METRICS: tuple[str, ...] = (
    "delta_macro_f1_vs_retrain",
    "delta_accuracy_vs_retrain",
    "delta_reject_rate_vs_retrain",
    "abs_diff_reject_rate_vs_retrain",
    "delta_probe_roc_auc_vs_retrain",
    "abs_diff_mia_roc_auc_vs_retrain",
    "abs_diff_mia_balanced_accuracy_vs_retrain",
    "abs_diff_mia_advantage_vs_retrain",
    "speedup_compute_vs_retrain",
)

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_CAMPAIGN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$")
_ATTEMPT_SUFFIX_RE = r"_a(?!0000)\d{4}"
EXPECTED_BIN_EDGES: tuple[float, ...] = tuple(i / 10.0 for i in range(11))
REQUIRED_POOLED_MIA_KEYS: tuple[str, ...] = (
    "method",
    "n_members",
    "n_nonmembers",
    "mia_roc_auc",
    "mia_balanced_accuracy",
    "mia_advantage",
    "confusion",
    "distance_from_retrain",
    "unavailable_reasons",
)
MIA_DISTANCE_KEYS: tuple[str, ...] = (
    "mia_roc_auc",
    "mia_balanced_accuracy",
    "mia_advantage",
)
VALID_PROBE_STATUSES: frozenset[str] = frozenset(
    {"converged", "nonconverged", "missing_probe_class"}
)
_PLACEHOLDER_IDS = frozenset(
    {
        "unassigned",
        "default",
        "placeholder",
        "todo",
        "tbd",
        "changeme",
        "final_eval_unassigned",
    }
)
PRIVATE_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "mydrive",
    "drive.google",
    "@gmail",
    "/content/drive",
    "users\\",
    "selsa",
    "lfw_funneled",
)

# Colorblind-safe Okabe-Ito palette for publication figures.
METHOD_COLORS: dict[str, str] = {
    "original": "#4D4D4D",
    "retrain": "#009E73",
    "fine_tuning": "#0072B2",
    "rl": "#E69F00",
    "salun": "#CC79A7",
}


def _is_hex40(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX40_RE.match(value))


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64_RE.match(value))


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _mean_and_sample_sd(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean_v = statistics.fmean(values)
    sd_v = statistics.stdev(values) if len(values) >= 2 else None
    return mean_v, sd_v


def _fmt_num(value: float | None, digits: int = 6) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def validate_eval_campaign_id(campaign_id: str) -> str:
    """Require an explicit, non-placeholder, path-safe evaluation campaign slug."""
    if not isinstance(campaign_id, str):
        raise ValueError("EVAL_CAMPAIGN_ID must be a non-empty string")
    cleaned = campaign_id.strip()
    if not cleaned or cleaned.lower() in _PLACEHOLDER_IDS:
        raise ValueError(
            "Set an explicit EVAL_CAMPAIGN_ID (e.g. 'phase3_eval_20261227_01'); "
            "empty or placeholder campaign IDs are rejected."
        )
    if ".." in cleaned or "/" in cleaned or "\\" in cleaned or not _CAMPAIGN_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid EVAL_CAMPAIGN_ID {campaign_id!r}; use 3-64 alphanumeric/._- characters."
        )
    return cleaned


def validate_eval_seeds(seeds: list[int] | tuple[int, ...]) -> list[int]:
    """Validate parameterized seed selection in {0, 1, 2}."""
    if not seeds:
        raise ValueError("SEEDS_TO_RUN must contain at least one seed in {0, 1, 2}")
    normalized: list[int] = []
    for item in seeds:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"Seed must be an integer, got {item!r}")
        if item not in FINAL_SEEDS:
            raise ValueError(f"Unsupported seed {item}; expected values in {FINAL_SEEDS}")
        if item in normalized:
            raise ValueError(f"Duplicate seed {item} in SEEDS_TO_RUN")
        normalized.append(item)
    return normalized


def validate_eval_resume_seeds(
    seeds: list[int] | tuple[int, ...],
    resume_seeds: list[int] | tuple[int, ...] = (),
) -> list[int]:
    """Validate explicit per-seed resume selection against SEEDS_TO_RUN."""
    validated_seeds = validate_eval_seeds(seeds)
    if not resume_seeds:
        return []
    normalized: list[int] = []
    for item in resume_seeds:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"Resume seed must be an integer, got {item!r}")
        if item not in FINAL_SEEDS:
            raise ValueError(f"Unsupported resume seed {item}; expected values in {FINAL_SEEDS}")
        if item in normalized:
            raise ValueError(f"Duplicate seed {item} in RESUME_SEEDS")
        if item not in validated_seeds:
            raise ValueError(
                f"Resume seed {item} is not included in SEEDS_TO_RUN={validated_seeds}"
            )
        normalized.append(item)
    return normalized


def require_protected_eval_access(
    *,
    repo_dir: Path,
    training_commit: str,
    eval_commit: str,
    execute: bool,
    confirm_execute: bool,
    required_tag: str = "eval-frozen",
) -> dict[str, Any]:
    """Enforce live protected-access gates at the exact point of staging or execution.

    Never relies on Python ``assert`` or a stale cached boolean. Re-queries Git
    for clean HEAD == ``eval_commit``, ``required_tag`` -> ``eval_commit``, and
    presence of the immutable ``training_commit`` object.
    """
    if not execute or not confirm_execute:
        raise PermissionError(
            "Protected staging/execution denied: require explicit double opt-in "
            "(execute=True AND confirm_execute=True)."
        )
    if training_commit != IMMUTABLE_TRAINING_COMMIT:
        raise PermissionError(
            f"Protected access denied: training_commit {training_commit!r} != "
            f"immutable {IMMUTABLE_TRAINING_COMMIT!r}."
        )
    if not _is_hex40(eval_commit):
        raise ValueError(f"eval_commit must be a 40-char lowercase SHA, got {eval_commit!r}")

    repo = Path(repo_dir).resolve()
    if not (repo / ".git").exists():
        raise PermissionError(f"Protected access denied: not a Git checkout: {repo}")

    def _run_git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    head_res = _run_git("rev-parse", "HEAD")
    if head_res.returncode != 0 or head_res.stdout.strip() != eval_commit:
        raise PermissionError(
            f"Protected access denied: checkout HEAD {head_res.stdout.strip()!r} != "
            f"expected eval_commit {eval_commit!r}."
        )

    status_res = _run_git("status", "--porcelain")
    if status_res.returncode != 0 or status_res.stdout.strip() != "":
        raise PermissionError("Protected access denied: evaluator checkout is not clean.")

    tag_res = _run_git("rev-list", "-n", "1", f"refs/tags/{required_tag}")
    if tag_res.returncode != 0 or tag_res.stdout.strip() != eval_commit:
        raise PermissionError(
            f"Protected access denied: refs/tags/{required_tag} does not resolve to {eval_commit}."
        )

    train_obj = _run_git("cat-file", "-e", f"{training_commit}^{{commit}}")
    if train_obj.returncode != 0:
        raise PermissionError(
            f"Protected access denied: immutable training commit {training_commit} "
            "is not present in the evaluator checkout."
        )

    return {
        "gate_passed": True,
        "repo_dir": str(repo),
        "head": eval_commit,
        "tag": required_tag,
        "training_commit": training_commit,
        "clean": True,
    }


def build_eval_runtime_assignment_guide(available_runtimes: int = 1) -> dict[str, Any]:
    """Return 1-, 2-, or 3-runtime assignment plan for Phase 3 final evaluation."""
    if available_runtimes not in (1, 2, 3):
        raise ValueError("available_runtimes must be 1, 2, or 3")
    plans: dict[int, list[dict[str, Any]]] = {
        1: [
            {
                "runtime": "Runtime A (NVIDIA L4)",
                "seeds": [0, 1, 2],
                "mode": "sequential",
                "notes": (
                    "Evaluate seed 0 first, verify seed_0/eval_manifest.json and "
                    "pooled_mia.json on Drive, then continue seeds 1 and 2 sequentially."
                ),
            }
        ],
        2: [
            {
                "runtime": "Runtime A (NVIDIA L4)",
                "seeds": [0, 2],
                "mode": "seed 0 first, then seed 2",
                "notes": "Verify seed 0 durable outputs before launching Runtime B.",
            },
            {
                "runtime": "Runtime B (NVIDIA L4)",
                "seeds": [1],
                "mode": "independent parallel after seed 0 verification",
                "notes": "Writes exclusively to <EVAL_ROOT>/seed_1.",
            },
        ],
        3: [
            {
                "runtime": "Runtime A (NVIDIA L4)",
                "seeds": [0],
                "mode": "start first & verify",
                "notes": "Verify seed 0 durable outputs before scaling out.",
            },
            {
                "runtime": "Runtime B (NVIDIA L4)",
                "seeds": [1],
                "mode": "independent parallel",
                "notes": "Writes exclusively to <EVAL_ROOT>/seed_1.",
            },
            {
                "runtime": "Runtime C (NVIDIA L4)",
                "seeds": [2],
                "mode": "independent parallel",
                "notes": "Writes exclusively to <EVAL_ROOT>/seed_2.",
            },
        ],
    }
    return {
        "available_runtimes": available_runtimes,
        "assignments": plans[available_runtimes],
        "rules": [
            "Require an approved, clean, eval-frozen tagged evaluator revision before staging.",
            "Keep training revision (e99e993...) distinct from the frozen evaluator revision.",
            "Bind eval_campaign_id via the validated persistent evaluation root directory name.",
            "Start seed 0 alone and verify durable outputs before scaling out.",
            "One worker process per seed; one writer per private seed_N subtree.",
            "Use a fresh local --out directory on every invocation, including --resume.",
            "Run scripts/build_report.py once as the sole aggregate report writer.",
        ],
    }


def stage_verified_training_seed_for_eval(
    *,
    source_training_root: Path,
    dest_training_root: Path,
    seed: int,
    expected_training_commit: str = IMMUTABLE_TRAINING_COMMIT,
    repo_dir: Path | None = None,
    eval_commit: str | None = None,
    execute: bool = False,
    confirm_execute: bool = False,
    required_tag: str = "eval-frozen",
) -> dict[str, Any]:
    """Stage one read-only training seed and SHA-256 verify all 21 checkpoints under /content.

    Enforces ``require_protected_eval_access(...)`` before reading any protected
    training artifacts, checks the trusted Sprint 7 training manifest SHA-256,
    never deserializes weights, and never modifies ``source_training_root``.
    """
    validate_eval_seeds([seed])
    if repo_dir is None or eval_commit is None:
        raise PermissionError(
            "Protected staging requires repo_dir and eval_commit to verify the live "
            "eval-frozen gate before touching training artifacts."
        )
    require_protected_eval_access(
        repo_dir=repo_dir,
        training_commit=expected_training_commit,
        eval_commit=eval_commit,
        execute=execute,
        confirm_execute=confirm_execute,
        required_tag=required_tag,
    )

    src_seed = (Path(source_training_root).resolve() / f"seed_{seed}").resolve()
    dst_seed = (Path(dest_training_root).resolve() / f"seed_{seed}").resolve()
    if dst_seed == src_seed or dst_seed.is_relative_to(src_seed):
        raise ValueError("Destination staging directory must be disjoint from read-only source")

    manifest_src = src_seed / "run_manifest.json"
    if not manifest_src.is_file():
        raise FileNotFoundError(f"Missing training manifest: {manifest_src}")

    raw_manifest_sha = sha256_file(manifest_src)
    expected_manifest_sha = TRUSTED_TRAINING_MANIFEST_SHA256[seed]
    if raw_manifest_sha != expected_manifest_sha:
        raise ValueError(
            f"Training seed_{seed} manifest SHA-256 mismatch against Sprint 7 closure ledger: "
            f"observed={raw_manifest_sha} expected={expected_manifest_sha}"
        )

    raw_manifest = json.loads(manifest_src.read_text(encoding="utf-8"))
    recorded_sha = raw_manifest.get("manifest_sha256")
    if not _is_hex64(recorded_sha):
        raise ValueError(f"Training manifest missing valid manifest_sha256: {manifest_src}")
    body = {k: v for k, v in raw_manifest.items() if k != "manifest_sha256"}
    if sha256(canonical_json_bytes(body)).hexdigest() != recorded_sha:
        raise ValueError(f"Corrupt training manifest checksum: {manifest_src}")
    if raw_manifest.get("commit_sha") != expected_training_commit:
        raise ValueError(
            f"Training commit mismatch in seed_{seed}: "
            f"{raw_manifest.get('commit_sha')} != {expected_training_commit}"
        )
    if raw_manifest.get("status") != "complete":
        raise ValueError(f"Training seed_{seed} status is {raw_manifest.get('status')!r}")
    runs = raw_manifest.get("runs")
    if not isinstance(runs, list) or len(runs) != EXPECTED_RUNS_PER_SEED:
        raise ValueError(
            f"Training seed_{seed} must contain {EXPECTED_RUNS_PER_SEED} completed runs"
        )

    dst_seed.mkdir(parents=True, exist_ok=False)
    manifest_dst = dst_seed / "run_manifest.json"
    shutil.copy2(manifest_src, manifest_dst)
    if sha256_file(manifest_dst) != raw_manifest_sha:
        raise RuntimeError(f"Manifest staging read-back mismatch for seed_{seed}")

    staged_checkpoints: list[dict[str, Any]] = []
    seen_rel: set[str] = set()
    total_bytes = 0
    for run in runs:
        rel = run.get("checkpoint")
        expected_ckpt_sha = run.get("checkpoint_sha256")
        if not isinstance(rel, str) or not rel or not _is_hex64(expected_ckpt_sha):
            raise ValueError(f"Invalid checkpoint record in seed_{seed}: {run.get('run_id')!r}")
        if rel in seen_rel:
            raise ValueError(f"Duplicate checkpoint path in seed_{seed}: {rel}")
        seen_rel.add(rel)

        src_ckpt = (src_seed / rel).resolve()
        dst_ckpt = (dst_seed / rel).resolve()
        if not src_ckpt.is_relative_to(src_seed) or not dst_ckpt.is_relative_to(dst_seed):
            raise ValueError(f"Escaping checkpoint path rejected: {rel}")
        if not src_ckpt.is_file():
            raise FileNotFoundError(f"Missing source checkpoint: {src_ckpt}")

        dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_ckpt, dst_ckpt)
        obs_sha = sha256_file(dst_ckpt)
        n_bytes = dst_ckpt.stat().st_size
        if n_bytes <= 0 or obs_sha != expected_ckpt_sha:
            raise ValueError(
                f"Staged checkpoint SHA-256 mismatch for {run.get('run_id')}: "
                f"observed={obs_sha} expected={expected_ckpt_sha}"
            )
        total_bytes += n_bytes
        staged_checkpoints.append(
            {
                "run_id": run.get("run_id"),
                "checkpoint_relpath": rel,
                "bytes": n_bytes,
                "sha256": obs_sha,
            }
        )

    return {
        "seed": seed,
        "training_commit": expected_training_commit,
        "training_manifest_sha256": raw_manifest_sha,
        "staged_seed_dir": str(dst_seed),
        "staged_checkpoint_count": len(staged_checkpoints),
        "total_bytes": total_bytes,
    }


def plan_and_preflight_eval_seeds(
    *,
    seeds: list[int] | tuple[int, ...],
    resume_seeds: list[int] | tuple[int, ...],
    persist_eval_root: Path,
    readonly_input_roots: tuple[Path, ...] = (),
    min_free_gib_per_seed: float = 2.0,
) -> dict[int, dict[str, Any]]:
    """Fail-fast per-seed validation and Drive preflight before launching any evaluator."""
    validated_seeds = validate_eval_seeds(seeds)
    validated_resume = set(validate_eval_resume_seeds(validated_seeds, resume_seeds))
    eval_root = Path(persist_eval_root).resolve()
    validate_eval_campaign_id(eval_root.name)

    errors: list[str] = []
    for seed in validated_seeds:
        seed_dir = (eval_root / f"seed_{seed}").resolve()
        for ro_root in readonly_input_roots:
            ro_resolved = Path(ro_root).resolve()
            if seed_dir == ro_resolved or seed_dir.is_relative_to(ro_resolved):
                errors.append(f"seed_{seed}: eval output overlaps read-only input {ro_resolved}")
        has_manifest = (seed_dir / "eval_manifest.json").is_file()
        is_non_empty = seed_dir.exists() and any(seed_dir.iterdir())

        if seed in validated_resume:
            if not has_manifest:
                if is_non_empty:
                    errors.append(
                        f"seed_{seed}: --resume requested but eval_manifest.json is missing in "
                        f"non-empty directory {seed_dir}. Preserve it and stop for review."
                    )
                else:
                    errors.append(
                        f"seed_{seed}: --resume requested but no eval_manifest.json exists "
                        f"under {seed_dir}."
                    )
        else:
            if is_non_empty:
                hint = (
                    f"add {seed} to RESUME_SEEDS to resume"
                    if has_manifest
                    else "preserve this directory and use a fresh EVAL_CAMPAIGN_ID"
                )
                errors.append(
                    f"seed_{seed}: fresh evaluation requested but {seed_dir} is non-empty ({hint})."
                )

    if errors:
        raise ValueError(
            "Invalid per-seed evaluation assignment before launch:\n  - " + "\n  - ".join(errors)
        )

    plans: dict[int, dict[str, Any]] = {}
    for seed in validated_seeds:
        seed_dir = eval_root / f"seed_{seed}"
        allow_resume = seed in validated_resume
        preflight = preflight_writable_session(
            persist_root=seed_dir,
            readonly_input_roots=readonly_input_roots,
            min_free_gib=min_free_gib_per_seed,
            allow_resume=allow_resume,
        )
        plans[seed] = {
            "seed": seed,
            "eval_campaign_id": eval_root.name,
            "persist_seed_dir": str(seed_dir),
            "resume": allow_resume,
            "preflight": preflight,
        }
    return plans


def build_evaluate_runs_command(
    *,
    python_executable: str,
    script_path: Path,
    campaign_root: Path,
    seed: int,
    training_commit: str,
    eval_commit: str,
    out_dir: Path,
    persist_root: Path,
    resume: bool = False,
    execute: bool = False,
    confirm_execute: bool = False,
    repo_dir: Path | None = None,
    required_tag: str = "eval-frozen",
) -> list[str]:
    """Build the Shared Interface v1 command for ``scripts/evaluate_runs.py``.

    Defaults to plan mode (omitting ``--execute``) with zero protected access.
    When ``execute=True``, rechecks ``require_protected_eval_access(...)`` live
    against ``repo_dir`` so a stale flag can never bypass the gate.
    """
    validate_eval_seeds([seed])
    if not _is_hex40(training_commit):
        raise ValueError(f"training_commit must be a 40-char lowercase SHA: {training_commit!r}")
    if not _is_hex40(eval_commit):
        raise ValueError(f"eval_commit must be a 40-char lowercase SHA: {eval_commit!r}")
    persist_path = Path(persist_root).resolve()
    validate_eval_campaign_id(persist_path.name)

    if execute:
        if repo_dir is None:
            raise PermissionError(
                "Passing --execute requires repo_dir for live clean/tag verification."
            )
        require_protected_eval_access(
            repo_dir=repo_dir,
            training_commit=training_commit,
            eval_commit=eval_commit,
            execute=execute,
            confirm_execute=confirm_execute,
            required_tag=required_tag,
        )

    out_path = Path(out_dir).resolve()
    train_path = Path(campaign_root).resolve()
    for other_name, other_path in (("persist_root", persist_path), ("campaign_root", train_path)):
        if (
            out_path == other_path
            or out_path.is_relative_to(other_path)
            or other_path.is_relative_to(out_path)
        ):
            raise ValueError(f"Local --out must be strictly disjoint from {other_name}")
    if (
        persist_path == train_path
        or persist_path.is_relative_to(train_path)
        or train_path.is_relative_to(persist_path)
    ):
        raise ValueError("--persist-root must be strictly disjoint from read-only --campaign-root")
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"Fresh local --out directory is mandatory even on resume: {out_path}"
        )

    cmd = [
        python_executable,
        str(script_path),
        "--campaign-root",
        str(train_path),
        "--seed",
        str(seed),
        "--training-commit",
        training_commit,
        "--eval-commit",
        eval_commit,
        "--out",
        str(out_path),
        "--persist-root",
        str(persist_path),
    ]
    if resume:
        cmd.append("--resume")
    if execute:
        cmd.append("--execute")
    return cmd


def build_report_command(
    *,
    python_executable: str,
    script_path: Path,
    eval_root: Path,
    training_commit: str,
    eval_commit: str,
    out_dir: Path,
) -> list[str]:
    """Build the Shared Interface v1 command for ``scripts/build_report.py``."""
    if not _is_hex40(training_commit):
        raise ValueError(f"training_commit must be a 40-char lowercase SHA: {training_commit!r}")
    if not _is_hex40(eval_commit):
        raise ValueError(f"eval_commit must be a 40-char lowercase SHA: {eval_commit!r}")
    return [
        python_executable,
        str(script_path),
        "--eval-root",
        str(Path(eval_root).resolve()),
        "--training-commit",
        training_commit,
        "--eval-commit",
        eval_commit,
        "--out",
        str(Path(out_dir).resolve()),
    ]


def _verify_canonical_eval_manifest(manifest_path: Path) -> dict[str, Any]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"eval_manifest.json must be a JSON object: {manifest_path}")
    recorded = raw.get("manifest_sha256")
    if not _is_hex64(recorded):
        raise ValueError(f"Missing or invalid manifest_sha256 in {manifest_path}")
    body = {k: v for k, v in raw.items() if k != "manifest_sha256"}
    computed = sha256(canonical_json_bytes(body)).hexdigest()
    if computed != recorded:
        raise ValueError(
            f"Corrupt eval_manifest.json checksum in {manifest_path}: "
            f"observed={computed} recorded={recorded}"
        )
    return raw


def _validate_reasons_map(value: Any, label: str, issues: list[str]) -> dict[str, str]:
    if not isinstance(value, dict):
        issues.append(f"{label}: unavailable_reasons must be a JSON object.")
        return {}
    cleaned: dict[str, str] = {}
    for key, reason in value.items():
        if not isinstance(key, str) or not key.strip():
            issues.append(f"{label}: unavailable_reasons contains empty key.")
            continue
        if not isinstance(reason, str) or not reason.strip():
            issues.append(f"{label}: unavailable_reasons[{key!r}] must be a non-empty string.")
            continue
        cleaned[key.strip()] = reason.strip()
    return cleaned


def _validate_confusion_matrix(
    cm: Any,
    class_ids: Any,
    target: str,
    method: str,
    n_retain: int,
    accuracy: float | None,
    macro_f1: float | None,
    reasons: dict[str, str],
    label: str,
) -> list[str]:
    issues: list[str] = []
    if not isinstance(class_ids, list) or tuple(class_ids) != EXPECTED_CLASS_IDS:
        return [f"{label}: class_ids must match exact ordered 62 public IDs P00..P61."]
    if not isinstance(cm, list) or len(cm) != 62:
        return [f"{label}: confusion_matrix must be 62x62."]
    target_idx = EXPECTED_CLASS_IDS.index(target)
    total = 0
    diag = 0
    row_sums = [0] * 62
    col_sums = [0] * 62
    for r_idx, row in enumerate(cm):
        if not isinstance(row, list) or len(row) != 62:
            return [f"{label}: confusion_matrix row {r_idx} width != 62."]
        for c_idx, cell in enumerate(row):
            if not _is_nonneg_int(cell):
                return [f"{label}: confusion_matrix[{r_idx}][{c_idx}] must be a non-negative int."]
            total += cell
            row_sums[r_idx] += cell
            col_sums[c_idx] += cell
            if r_idx == c_idx:
                diag += cell
        if r_idx == target_idx and row_sums[r_idx] != 0:
            issues.append(
                f"{label}: confusion_matrix target row {target} must sum to 0, "
                f"got {row_sums[r_idx]}."
            )
    if method == "retrain" and col_sums[target_idx] != 0:
        issues.append(
            f"{label}: Retrain confusion_matrix target column {target} must sum to 0 "
            f"(no target output), got {col_sums[target_idx]}."
        )
    if total != n_retain:
        issues.append(f"{label}: confusion_matrix total {total} != n_retain {n_retain}.")
    if (
        accuracy is not None
        and total > 0
        and not math.isclose(diag / total, accuracy, abs_tol=1e-6)
    ):
        issues.append(
            f"{label}: confusion_matrix trace/total {diag / total:.6f} != accuracy {accuracy:.6f}."
        )
    # Reconcile retained Macro-F1 over the 61 retained labels using 2*diag/(row_sum + col_sum),
    # respecting the evaluator's missing-retained-class convention.
    retained_indices = [i for i in range(62) if i != target_idx]
    if total > 0 and all(row_sums[i] > 0 for i in retained_indices):
        f1_vals = [
            (2.0 * cm[i][i] / (row_sums[i] + col_sums[i]))
            if (row_sums[i] + col_sums[i]) > 0
            else 0.0
            for i in retained_indices
        ]
        exp_macro_f1 = statistics.fmean(f1_vals)
        if macro_f1 is None or not math.isclose(macro_f1, exp_macro_f1, abs_tol=1e-6):
            issues.append(
                f"{label}: macro_f1 ({macro_f1}) != confusion-matrix retained Macro-F1 "
                f"({exp_macro_f1:.6f})."
            )
    else:
        if macro_f1 is not None:
            issues.append(
                f"{label}: macro_f1 must be null when at least one retained class has 0 support."
            )
        elif "macro_f1" not in reasons:
            issues.append(f"{label}: null macro_f1 missing macro_f1 reason.")
    return issues


def _validate_counts(counts: Any, n_retain: int, n_forget: int, label: str) -> list[str]:
    issues: list[str] = []
    if not isinstance(counts, dict) or set(counts.keys()) != set(EXPECTED_PARTITIONS):
        return [f"{label}: counts must map exact partitions {list(EXPECTED_PARTITIONS)}."]
    for part in EXPECTED_PARTITIONS:
        group = counts.get(part)
        if not isinstance(group, dict) or set(group.keys()) != {"retain", "forget"}:
            issues.append(f"{label}: counts[{part!r}] must contain exact keys retain/forget.")
            continue
        if not _is_nonneg_int(group["retain"]) or not _is_nonneg_int(group["forget"]):
            issues.append(f"{label}: counts[{part!r}] values must be non-negative integers.")
    if not issues:
        if counts["test"]["retain"] != n_retain or counts["test"]["forget"] != n_forget:
            issues.append(
                f"{label}: counts['test'] ({counts['test']}) does not match "
                f"n_retain={n_retain}, n_forget={n_forget}."
            )
    return issues


def _reconcile_binary_confusion(
    conf: Any,
    n_pos: int,
    n_neg: int,
    reported_ba: float | None,
    label: str,
    issues: list[str],
) -> dict[str, int] | None:
    if not isinstance(conf, dict) or set(conf.keys()) != {"tp", "fp", "tn", "fn"}:
        issues.append(f"{label}: confusion must have exact keys tp/fp/tn/fn.")
        return None
    if not all(_is_nonneg_int(conf[k]) for k in ("tp", "fp", "tn", "fn")):
        issues.append(f"{label}: confusion counts must be non-negative integers.")
        return None
    tp, fp, tn, fn = conf["tp"], conf["fp"], conf["tn"], conf["fn"]
    if tp + fn != n_pos:
        issues.append(f"{label}: confusion tp+fn ({tp + fn}) != n_pos ({n_pos}).")
    if fp + tn != n_neg:
        issues.append(f"{label}: confusion fp+tn ({fp + tn}) != n_neg ({n_neg}).")
    if reported_ba is not None and n_pos > 0 and n_neg > 0:
        expected_ba = 0.5 * ((tp / n_pos) + (tn / n_neg))
        if not math.isclose(reported_ba, expected_ba, abs_tol=1e-6):
            issues.append(
                f"{label}: balanced accuracy {reported_ba:.6f} != recomputed "
                f"confusion balanced accuracy {expected_ba:.6f}."
            )
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _extract_diagnostics(
    diag: Any,
    method: str,
    target: str,
    n_retain: int,
    n_forget: int,
    counts: dict[str, Any],
    scalars: dict[str, float | None],
    reasons: dict[str, str],
    label: str,
    issues: list[str],
) -> dict[str, Any]:
    if not isinstance(diag, dict):
        issues.append(f"{label}: diagnostics must be a JSON object.")
        return {}

    required_diag = (
        "outcomes",
        "target_scores",
        "forget_top1_counts",
        "target_top1_rate",
        "probe",
        "mia",
    )
    missing_diag = [k for k in required_diag if k not in diag]
    if missing_diag:
        issues.append(f"{label}: diagnostics missing required keys: {missing_diag}.")

    # 1. Outcomes reconciliation against shares and retain_reject_rate.
    outcomes = diag.get("outcomes")
    if not isinstance(outcomes, dict) or set(outcomes.keys()) != {
        "recognized",
        "unknown",
        "other",
        "retain_rejected",
    }:
        issues.append(
            f"{label}: diagnostics.outcomes must have exact keys "
            "recognized/unknown/other/retain_rejected."
        )
        outcomes = {}
    else:
        if scalars["threshold"] is not None:
            for ok in ("recognized", "unknown", "other", "retain_rejected"):
                if not _is_nonneg_int(outcomes[ok]):
                    issues.append(
                        f"{label}: diagnostics.outcomes[{ok!r}] must be non-negative int."
                    )
            if all(_is_nonneg_int(outcomes[ok]) for ok in ("recognized", "unknown", "other")):
                o_sum = outcomes["recognized"] + outcomes["unknown"] + outcomes["other"]
                if o_sum != n_forget:
                    issues.append(
                        f"{label}: diagnostics.outcomes sum {o_sum} != n_forget {n_forget}."
                    )
                if scalars["target_rate"] is not None and not math.isclose(
                    scalars["target_rate"], outcomes["recognized"] / n_forget, abs_tol=1e-6
                ):
                    issues.append(f"{label}: target_rate disagrees with outcomes.recognized.")
                if scalars["reject_rate"] is not None and not math.isclose(
                    scalars["reject_rate"], outcomes["unknown"] / n_forget, abs_tol=1e-6
                ):
                    issues.append(f"{label}: reject_rate disagrees with outcomes.unknown.")
                if scalars["other_share"] is not None and not math.isclose(
                    scalars["other_share"], outcomes["other"] / n_forget, abs_tol=1e-6
                ):
                    issues.append(f"{label}: other_share disagrees with outcomes.other.")
                if method == "retrain" and outcomes["recognized"] != 0:
                    issues.append(
                        f"{label}: Retrain outcomes.recognized must be 0, "
                        f"got {outcomes['recognized']}."
                    )
            if (
                _is_nonneg_int(outcomes["retain_rejected"])
                and scalars["retain_reject_rate"] is not None
            ):
                if not math.isclose(
                    scalars["retain_reject_rate"],
                    outcomes["retain_rejected"] / n_retain,
                    abs_tol=1e-6,
                ):
                    issues.append(
                        f"{label}: retain_reject_rate disagrees with outcomes.retain_rejected."
                    )

    # 2. Target top-1 rate and forget_top1_counts reconciliation against n_forget.
    t_top1 = diag.get("target_top1_rate")
    if method == "retrain":
        if t_top1 is not None:
            issues.append(f"{label}: Retrain target_top1_rate must be null (no target head).")
            t_top1 = None
        elif "target_top1_rate" not in reasons:
            issues.append(f"{label}: Retrain null target_top1_rate missing exact reason.")
    elif t_top1 is None:
        if "target_top1_rate" not in reasons:
            issues.append(f"{label}: null target_top1_rate missing field-specific reason.")
    elif not _is_finite_number(t_top1) or not (0.0 <= float(t_top1) <= 1.0):
        issues.append(f"{label}: invalid diagnostics.target_top1_rate={t_top1!r}.")
        t_top1 = None
    else:
        t_top1 = float(t_top1)

    expected_retained = set(EXPECTED_CLASS_IDS) - {target}
    forget_top1 = diag.get("forget_top1_counts")
    forget_top1_clean: dict[str, int] = {}
    forget_top1_total: int | None = None
    raw_target_top1_count: int | None = None
    if not isinstance(forget_top1, dict) or set(forget_top1.keys()) != expected_retained:
        issues.append(
            f"{label}: diagnostics.forget_top1_counts must be keyed by the exact 61 retained IDs."
        )
    elif not all(_is_nonneg_int(v) for v in forget_top1.values()):
        issues.append(f"{label}: diagnostics.forget_top1_counts values must be non-negative ints.")
    else:
        forget_top1_clean = {k: int(v) for k, v in forget_top1.items()}
        forget_top1_total = sum(forget_top1_clean.values())
        if method == "retrain":
            if forget_top1_total != n_forget:
                issues.append(
                    f"{label}: Retrain forget_top1_counts sum {forget_top1_total} != "
                    f"n_forget {n_forget}."
                )
        elif t_top1 is not None:
            raw_target_top1_count = round(t_top1 * n_forget)
            if not math.isclose(raw_target_top1_count / n_forget, t_top1, abs_tol=1e-6):
                issues.append(
                    f"{label}: target_top1_rate {t_top1:.6f} is not an integer count / n_forget."
                )
            if forget_top1_total + raw_target_top1_count != n_forget:
                issues.append(
                    f"{label}: forget_top1_counts sum ({forget_top1_total}) + raw target top-1 "
                    f"count ({raw_target_top1_count}) != n_forget ({n_forget})."
                )

    # 3. Target score distribution (10 bins + 11 edges) preservation and validation.
    t_scores = diag.get("target_scores")
    ts_mean = ts_med = ts_min = ts_max = None
    ts_edges: list[float] | None = None
    ts_hist: list[int] | None = None
    if method == "retrain":
        if t_scores is not None:
            issues.append(f"{label}: Retrain target_scores must be null (no target head).")
        elif "target_scores" not in reasons:
            issues.append(f"{label}: Retrain null target_scores missing exact reason.")
    elif t_scores is None:
        if "target_scores" not in reasons:
            issues.append(f"{label}: null target_scores missing field-specific reason.")
    elif not isinstance(t_scores, dict):
        issues.append(f"{label}: diagnostics.target_scores must be a dict or null.")
    else:
        req_ts = ("mean", "median", "min", "max", "bin_edges", "histogram")
        if any(k not in t_scores for k in req_ts):
            issues.append(f"{label}: diagnostics.target_scores missing required keys.")
        else:
            vals = [t_scores[k] for k in ("mean", "median", "min", "max")]
            if not all(_is_finite_number(v) and 0.0 <= float(v) <= 1.0 for v in vals):
                issues.append(f"{label}: target_scores summary stats must be finite in [0, 1].")
            else:
                ts_mean, ts_med, ts_min, ts_max = (float(v) for v in vals)
                if not (ts_min <= ts_med + 1e-12 and ts_med <= ts_max + 1e-12):
                    issues.append(f"{label}: target_scores min/median/max ordering invalid.")
                if not (ts_min <= ts_mean + 1e-12 and ts_mean <= ts_max + 1e-12):
                    issues.append(f"{label}: target_scores mean outside [min, max].")
            edges = t_scores.get("bin_edges")
            hist = t_scores.get("histogram")
            if (
                not isinstance(edges, list)
                or len(edges) != 11
                or not all(
                    _is_finite_number(e) and math.isclose(float(e), exp, abs_tol=1e-9)
                    for e, exp in zip(edges, EXPECTED_BIN_EDGES, strict=True)
                )
            ):
                issues.append(f"{label}: target_scores.bin_edges must be 11 edges from 0.0 to 1.0.")
            else:
                ts_edges = [float(e) for e in edges]
            if (
                not isinstance(hist, list)
                or len(hist) != 10
                or not all(_is_nonneg_int(v) for v in hist)
            ):
                issues.append(
                    f"{label}: target_scores.histogram must contain 10 non-negative ints."
                )
            else:
                ts_hist = [int(v) for v in hist]
                if sum(ts_hist) != n_forget:
                    issues.append(
                        f"{label}: target_scores.histogram sum {sum(ts_hist)} "
                        f"!= n_forget {n_forget}."
                    )

    # 4. Probe diagnostics validation & confusion reconciliation.
    probe = diag.get("probe")
    probe_conf: dict[str, int] = {}
    if not isinstance(probe, dict):
        issues.append(f"{label}: diagnostics.probe must be a dict.")
        probe = {}
    else:
        if probe.get("status") not in VALID_PROBE_STATUSES:
            issues.append(f"{label}: invalid diagnostics.probe.status={probe.get('status')!r}.")
        if probe.get("positive_class") != "forget":
            issues.append(
                f"{label}: diagnostics.probe.positive_class={probe.get('positive_class')!r} "
                "!= 'forget'."
            )
        if "confusion" not in probe:
            issues.append(f"{label}: diagnostics.probe missing confusion key.")
        elif probe["confusion"] is None:
            if "probe_confusion" not in reasons:
                issues.append(f"{label}: null probe.confusion missing probe_confusion reason.")
        else:
            checked = _reconcile_binary_confusion(
                probe["confusion"],
                n_forget,
                n_retain,
                scalars["probe_balanced_accuracy"],
                f"{label} probe",
                issues,
            )
            if checked is not None:
                probe_conf = checked

    # 5. Membership diagnostics validation & confusion reconciliation.
    mia = diag.get("mia")
    mia_conf: dict[str, int] = {}
    mia_dist: dict[str, Any] = {}
    if not isinstance(mia, dict):
        issues.append(f"{label}: diagnostics.mia must be a dict.")
        mia = {}
    else:
        if mia.get("direction") != "greater_or_equal":
            issues.append(f"{label}: diagnostics.mia.direction != 'greater_or_equal'.")
        if mia.get("tie_rule") != "highest_threshold":
            issues.append(f"{label}: diagnostics.mia.tie_rule != 'highest_threshold'.")
        if mia.get("cohort") != "target_train_vs_target_test":
            issues.append(f"{label}: diagnostics.mia.cohort != 'target_train_vs_target_test'.")
        ret_diag = mia.get("retained_diagnostic")
        if not isinstance(ret_diag, str) or not ret_diag.strip():
            issues.append(f"{label}: diagnostics.mia.retained_diagnostic missing.")
        if "threshold" not in mia:
            issues.append(f"{label}: diagnostics.mia missing threshold key.")
        elif mia["threshold"] is None and "mia_threshold" not in reasons:
            issues.append(f"{label}: null mia.threshold missing mia_threshold reason.")
        elif mia["threshold"] is not None and not _is_finite_number(mia["threshold"]):
            issues.append(f"{label}: non-finite mia.threshold={mia['threshold']!r}.")

        if "confusion" not in mia:
            issues.append(f"{label}: diagnostics.mia missing confusion key.")
        elif mia["confusion"] is None:
            if "mia_confusion" not in reasons:
                issues.append(f"{label}: null mia.confusion missing mia_confusion reason.")
        elif isinstance(counts.get("train"), dict) and isinstance(counts.get("test"), dict):
            checked = _reconcile_binary_confusion(
                mia["confusion"],
                counts["train"]["forget"],
                counts["test"]["forget"],
                scalars["mia_balanced_accuracy"],
                f"{label} mia",
                issues,
            )
            if checked is not None:
                mia_conf = checked

        raw_dist = mia.get("distance_from_retrain")
        if not isinstance(raw_dist, dict) or set(raw_dist.keys()) != set(MIA_DISTANCE_KEYS):
            issues.append(
                f"{label}: diagnostics.mia.distance_from_retrain must have exact keys "
                f"{list(MIA_DISTANCE_KEYS)}."
            )
        else:
            mia_dist = raw_dist
            for dk in MIA_DISTANCE_KEYS:
                dv = raw_dist[dk]
                if dv is None:
                    if f"mia_distance.{dk}" not in reasons:
                        issues.append(
                            f"{label}: null mia.distance_from_retrain[{dk!r}] missing "
                            f"mia_distance.{dk} reason."
                        )
                elif not _is_finite_number(dv) or float(dv) < 0.0:
                    issues.append(f"{label}: invalid mia.distance_from_retrain[{dk!r}]={dv!r}.")

    return {
        "outcome_recognized": outcomes.get("recognized"),
        "outcome_unknown": outcomes.get("unknown"),
        "outcome_other": outcomes.get("other"),
        "outcome_retain_rejected": outcomes.get("retain_rejected"),
        "target_top1_rate": t_top1,
        "raw_target_top1_count": raw_target_top1_count,
        "target_score_mean": ts_mean,
        "target_score_median": ts_med,
        "target_score_min": ts_min,
        "target_score_max": ts_max,
        "target_score_bin_edges": ts_edges,
        "target_score_histogram": ts_hist,
        "forget_top1_counts": forget_top1_clean,
        "forget_top1_counts_total": forget_top1_total,
        "probe_status": probe.get("status"),
        "probe_positive_class": probe.get("positive_class"),
        "probe_iterations": probe.get("iterations"),
        "probe_forget_recall": probe.get("forget_recall"),
        "probe_retain_recall": probe.get("retain_recall"),
        "probe_tp": probe_conf.get("tp"),
        "probe_fp": probe_conf.get("fp"),
        "probe_tn": probe_conf.get("tn"),
        "probe_fn": probe_conf.get("fn"),
        "mia_threshold": mia.get("threshold"),
        "mia_direction": mia.get("direction"),
        "mia_tie_rule": mia.get("tie_rule"),
        "mia_cohort": mia.get("cohort"),
        "mia_retained_diagnostic": mia.get("retained_diagnostic"),
        "mia_tp": mia_conf.get("tp"),
        "mia_fp": mia_conf.get("fp"),
        "mia_tn": mia_conf.get("tn"),
        "mia_fn": mia_conf.get("fn"),
        "diag_mia_dist_auc": mia_dist.get("mia_roc_auc"),
        "diag_mia_dist_bal_acc": mia_dist.get("mia_balanced_accuracy"),
        "diag_mia_dist_advantage": mia_dist.get("mia_advantage"),
    }


def _validate_run_id_alignment(
    seed: int, method: str, targets: list[str], run_id: str
) -> str | None:
    if method == "original":
        pattern = re.compile(rf"^original_s{seed}{_ATTEMPT_SUFFIX_RE}$")
        if not pattern.match(run_id):
            return (
                f"Original run_id {run_id!r} does not match canonical pattern "
                f"'original_s{seed}_aNNNN' (positive 4-digit attempt)."
            )
        if targets != list(FINAL_TARGETS):
            return f"Original targets {targets!r} != {list(FINAL_TARGETS)!r}."
    else:
        if len(targets) != 1 or targets[0] not in FINAL_TARGETS:
            return f"Non-original run {run_id!r} must have exactly 1 valid target row."
        pattern = re.compile(
            rf"^{re.escape(method)}_{re.escape(targets[0])}_s{seed}{_ATTEMPT_SUFFIX_RE}$"
        )
        if not pattern.match(run_id):
            return (
                f"Run {run_id!r} does not match canonical pattern "
                f"'{method}_{targets[0]}_s{seed}_aNNNN' (positive 4-digit attempt)."
            )
    return None


def load_and_audit_eval_seed(
    seed_dir: Path,
    expected_seed: int,
    *,
    expected_training_commit: str,
    expected_eval_commit: str,
    expected_eval_campaign_id: str | None = None,
    expected_split_sha256: str | None = None,
    expected_config_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Load and strictly verify one seed's Phase 3 evaluation artifacts."""
    validate_eval_seeds([expected_seed])
    if not _is_hex40(expected_training_commit):
        raise ValueError(f"Invalid expected_training_commit: {expected_training_commit!r}")
    if not _is_hex40(expected_eval_commit):
        raise ValueError(f"Invalid expected_eval_commit: {expected_eval_commit!r}")

    seed_root = Path(seed_dir).resolve()
    manifest_path = seed_root / "eval_manifest.json"
    pooled_path = seed_root / "pooled_mia.json"

    empty_shell = {
        "seed": expected_seed,
        "seed_dir": str(seed_root),
        "campaign_id": None,
        "eval_campaign_id": None,
        "training_commit": None,
        "eval_commit": None,
        "split_sha256": None,
        "config_hashes": None,
        "rows": [],
        "unique_runs": [],
        "pooled_mia_rows": [],
    }
    if not seed_root.is_dir() or not manifest_path.is_file():
        return {
            **empty_shell,
            "present": False,
            "manifest_valid": False,
            "status": "missing",
            "is_complete": False,
            "issues": [f"Seed {expected_seed} directory or eval_manifest.json is missing."],
        }

    try:
        manifest = _verify_canonical_eval_manifest(manifest_path)
    except Exception as exc:
        return {
            **empty_shell,
            "present": True,
            "manifest_valid": False,
            "status": "corrupt",
            "is_complete": False,
            "issues": [str(exc)],
        }

    issues: list[str] = []
    missing_keys = [k for k in REQUIRED_MANIFEST_KEYS if k not in manifest]
    if missing_keys:
        issues.append(f"Seed {expected_seed} eval_manifest.json missing keys: {missing_keys}.")

    if manifest.get("schema_version") != SCHEMA_VERSION:
        issues.append(
            f"Seed {expected_seed} schema_version {manifest.get('schema_version')!r} != "
            f"{SCHEMA_VERSION}."
        )
    if manifest.get("seed") != expected_seed:
        issues.append(f"Seed {expected_seed} manifest seed {manifest.get('seed')!r} mismatch.")

    campaign_id = manifest.get("campaign_id")
    if campaign_id != IMMUTABLE_TRAINING_CAMPAIGN_ID:
        issues.append(
            f"Seed {expected_seed} training campaign_id {campaign_id!r} != "
            f"{IMMUTABLE_TRAINING_CAMPAIGN_ID!r}."
        )

    eval_campaign_id = manifest.get("eval_campaign_id")
    try:
        eval_campaign_id = validate_eval_campaign_id(eval_campaign_id)
        if expected_eval_campaign_id is not None and eval_campaign_id != expected_eval_campaign_id:
            issues.append(
                f"Seed {expected_seed} eval_campaign_id {eval_campaign_id!r} != "
                f"expected {expected_eval_campaign_id!r}."
            )
    except ValueError as exc:
        issues.append(f"Seed {expected_seed} invalid eval_campaign_id: {exc}")
        eval_campaign_id = None

    t_commit = manifest.get("training_commit")
    if t_commit != expected_training_commit:
        issues.append(
            f"Seed {expected_seed} training_commit {t_commit!r} != {expected_training_commit!r}."
        )
    e_commit = manifest.get("eval_commit")
    if e_commit != expected_eval_commit:
        issues.append(
            f"Seed {expected_seed} eval_commit {e_commit!r} != {expected_eval_commit!r}."
        )

    split_sha = manifest.get("split_sha256")
    if not _is_hex64(split_sha):
        issues.append(f"Seed {expected_seed} manifest missing valid 64-char split_sha256.")
    elif expected_split_sha256 is not None and split_sha != expected_split_sha256:
        issues.append(
            f"Seed {expected_seed} split_sha256 {split_sha} != expected {expected_split_sha256}."
        )

    cfg_hashes = manifest.get("config_hashes")
    if not isinstance(cfg_hashes, dict) or not cfg_hashes:
        issues.append(f"Seed {expected_seed} manifest missing config_hashes.")
    else:
        bad_cfg = [k for k, v in cfg_hashes.items() if not _is_hex64(v)]
        if bad_cfg:
            issues.append(f"Seed {expected_seed} invalid config_hashes for keys: {bad_cfg}.")
        if expected_config_hashes is not None and cfg_hashes != expected_config_hashes:
            issues.append(f"Seed {expected_seed} config_hashes do not match expected hashes.")

    status = str(manifest.get("status", "unknown"))
    if status != "complete":
        issues.append(f"Seed {expected_seed} status is {status!r} (expected 'complete').")

    # 1. Verify runs and test_metrics.json files first so cohort sums can validate pooled_mia.json.
    raw_runs = manifest.get("runs")
    parsed_rows: list[dict[str, Any]] = []
    unique_runs: dict[str, dict[str, Any]] = {}
    seen_metrics_paths: set[str] = set()
    seen_row_keys: set[tuple[int, str, str]] = set()
    expected_row_keys = {
        (expected_seed, target, method)
        for target in FINAL_TARGETS
        for method in FINAL_METHODS
    }
    target_counts_ref: dict[str, dict[str, dict[str, int]]] = {}

    if not isinstance(raw_runs, list):
        issues.append(f"Seed {expected_seed} manifest runs must be a list.")
    else:
        for entry in raw_runs:
            if not isinstance(entry, dict):
                issues.append(f"Seed {expected_seed} manifest contains non-dict run entry.")
                continue
            missing_r = [k for k in REQUIRED_RUN_ENTRY_KEYS if k not in entry]
            if missing_r:
                issues.append(f"Seed {expected_seed} run entry missing keys: {missing_r}.")
                continue

            run_id = str(entry["run_id"]).strip()
            method = str(entry["method"]).strip()
            ckpt_sha = entry["checkpoint_sha256"]
            m_rel = str(entry["metrics_path"]).strip()
            m_sha = entry["metrics_sha256"]
            r_status = entry["status"]

            if not run_id or method not in FINAL_METHODS or r_status != "complete":
                issues.append(
                    f"Seed {expected_seed} invalid run entry: run_id={run_id!r}, "
                    f"method={method!r}, status={r_status!r}."
                )
                continue
            if not _is_hex64(ckpt_sha) or not _is_hex64(m_sha):
                issues.append(f"Seed {expected_seed} run {run_id} has invalid SHA-256 digest(s).")
                continue
            if run_id in unique_runs:
                issues.append(f"Seed {expected_seed} duplicate run_id in manifest: {run_id}.")
                continue
            if m_rel in seen_metrics_paths:
                issues.append(f"Seed {expected_seed} duplicate metrics_path: {m_rel}.")
                continue
            expected_m_rel = f"runs/{run_id}/test_metrics.json"
            if m_rel != expected_m_rel:
                issues.append(
                    f"Seed {expected_seed} run {run_id} non-canonical metrics_path {m_rel!r} "
                    f"!= {expected_m_rel!r}."
                )
                continue
            seen_metrics_paths.add(m_rel)

            m_path = (seed_root / m_rel).resolve()
            if not m_path.is_relative_to(seed_root):
                issues.append(f"Seed {expected_seed} escaping metrics_path rejected: {m_rel}.")
                continue
            if not m_path.is_file():
                issues.append(f"Seed {expected_seed} missing metrics file: {m_rel}.")
                continue
            obs_m_sha = sha256_file(m_path)
            if obs_m_sha != m_sha:
                issues.append(
                    f"Seed {expected_seed} metrics_sha256 mismatch for {run_id}: "
                    f"observed={obs_m_sha} recorded={m_sha}."
                )
                continue

            try:
                tm = json.loads(m_path.read_text(encoding="utf-8"))
            except Exception as exc:
                issues.append(f"Seed {expected_seed} invalid JSON in {m_rel}: {exc}")
                continue

            if tm.get("schema_version") != SCHEMA_VERSION:
                issues.append(f"Seed {expected_seed} {run_id} bad test_metrics schema_version.")
            if tm.get("seed") != expected_seed or tm.get("run_id") != run_id:
                issues.append(f"Seed {expected_seed} {run_id} identity mismatch in test_metrics.")
            if tm.get("method") != method or tm.get("checkpoint_sha256") != ckpt_sha:
                issues.append(
                    f"Seed {expected_seed} {run_id} method or checkpoint_sha256 mismatch."
                )

            timing = tm.get("timing")
            if not isinstance(timing, dict):
                issues.append(f"Seed {expected_seed} {run_id} missing timing object.")
                continue
            timing_clean: dict[str, float] = {}
            bad_timing = False
            for tkey in REQUIRED_TIMING_KEYS:
                tval = timing.get(tkey)
                if not _is_finite_number(tval) or tval < 0:
                    issues.append(f"Seed {expected_seed} {run_id} invalid timing.{tkey}={tval!r}.")
                    bad_timing = True
                else:
                    timing_clean[tkey] = float(tval)
            if bad_timing:
                continue
            if timing_clean["mask_seconds"] > timing_clean["compute_seconds"] + 1e-9:
                issues.append(
                    f"Seed {expected_seed} {run_id} mask_seconds exceeds compute_seconds."
                )

            tm_rows = tm.get("rows")
            expected_n_rows = len(FINAL_TARGETS) if method == "original" else 1
            if not isinstance(tm_rows, list) or len(tm_rows) != expected_n_rows:
                issues.append(
                    f"Seed {expected_seed} {run_id} ({method}) expected {expected_n_rows} row(s)."
                )
                continue

            row_targets = [str(r.get("target", "")).strip() for r in tm_rows if isinstance(r, dict)]
            align_err = _validate_run_id_alignment(expected_seed, method, row_targets, run_id)
            if align_err:
                issues.append(f"Seed {expected_seed}: {align_err}")

            unique_runs[run_id] = {
                "seed": expected_seed,
                "run_id": run_id,
                "method": method,
                "checkpoint_sha256": ckpt_sha,
                **timing_clean,
            }

            for raw_row in tm_rows:
                if not isinstance(raw_row, dict):
                    issues.append(f"Seed {expected_seed} {run_id} contains non-dict row.")
                    continue
                missing_rk = [k for k in REQUIRED_ROW_KEYS if k not in raw_row]
                if missing_rk:
                    issues.append(f"Seed {expected_seed} {run_id} row missing keys: {missing_rk}.")
                    continue

                target = str(raw_row["target"]).strip()
                partition = str(raw_row["partition"]).strip()
                row_label = f"Seed {expected_seed} {run_id} ({target})"
                if target not in FINAL_TARGETS:
                    issues.append(f"{row_label}: unexpected target {target!r}.")
                    continue
                if partition != "test":
                    issues.append(f"{row_label}: partition={partition!r} (expected 'test').")
                    continue

                row_key = (expected_seed, target, method)
                if row_key in seen_row_keys:
                    issues.append(f"Seed {expected_seed} duplicate evaluation row {row_key}.")
                    continue
                seen_row_keys.add(row_key)

                n_retain = raw_row["n_retain"]
                n_forget = raw_row["n_forget"]
                if (
                    not _is_nonneg_int(n_retain)
                    or n_retain <= 0
                    or not _is_nonneg_int(n_forget)
                    or n_forget <= 0
                ):
                    issues.append(f"{row_label}: invalid n_retain/n_forget.")
                    continue

                reasons = _validate_reasons_map(
                    raw_row.get("unavailable_reasons"), row_label, issues
                )

                # Strict field-specific null reason and range validation.
                scalars: dict[str, float | None] = {}
                for mkey in UNIT_INTERVAL_METRICS:
                    mval = raw_row.get(mkey)
                    if mval is None:
                        if mkey not in reasons:
                            issues.append(
                                f"{row_label}: null {mkey} missing exact field-specific reason."
                            )
                        scalars[mkey] = None
                    elif _is_finite_number(mval) and 0.0 <= float(mval) <= 1.0:
                        scalars[mkey] = float(mval)
                    else:
                        issues.append(f"{row_label}: {mkey}={mval!r} outside valid range [0, 1].")
                        scalars[mkey] = None

                for mkey in SIGNED_INTERVAL_METRICS:
                    mval = raw_row.get(mkey)
                    if mval is None:
                        if mkey not in reasons:
                            issues.append(
                                f"{row_label}: null {mkey} missing exact field-specific reason."
                            )
                        scalars[mkey] = None
                    elif _is_finite_number(mval) and -1.0 <= float(mval) <= 1.0:
                        scalars[mkey] = float(mval)
                    else:
                        issues.append(f"{row_label}: {mkey}={mval!r} outside valid range [-1, 1].")
                        scalars[mkey] = None

                # Three forgetting shares must sum to 1 when defined.
                f_shares = (scalars["target_rate"], scalars["reject_rate"], scalars["other_share"])
                if all(v is not None for v in f_shares):
                    share_sum = sum(v for v in f_shares if v is not None)
                    if not math.isclose(share_sum, 1.0, abs_tol=1e-6):
                        issues.append(
                            f"{row_label}: target_rate + reject_rate + other_share = "
                            f"{share_sum:.6f} != 1.0."
                        )

                # Validate signed membership advantage identity: advantage == 2 * bal_acc - 1.
                mia_ba = scalars["mia_balanced_accuracy"]
                mia_adv = scalars["mia_advantage"]
                if mia_ba is not None and mia_adv is not None:
                    expected_adv = 2.0 * mia_ba - 1.0
                    if not math.isclose(mia_adv, expected_adv, abs_tol=1e-6):
                        issues.append(
                            f"{row_label}: signed mia_advantage {mia_adv:.6f} != "
                            f"2*mia_balanced_accuracy - 1 ({expected_adv:.6f})."
                        )

                # Validate Retrain structural zero target recognition & self-comparisons.
                if method == "retrain":
                    if scalars["target_rate"] is not None and not math.isclose(
                        scalars["target_rate"], 0.0, abs_tol=1e-9
                    ):
                        issues.append(
                            f"{row_label}: Retrain target_rate must be 0.0, "
                            f"got {scalars['target_rate']}."
                        )
                    if scalars["retained_agreement"] is not None and not math.isclose(
                        scalars["retained_agreement"], 1.0, abs_tol=1e-6
                    ):
                        issues.append(
                            f"{row_label}: Retrain self retained_agreement must be 1.0, "
                            f"got {scalars['retained_agreement']}."
                        )
                    if scalars["linear_cka"] is not None and not math.isclose(
                        scalars["linear_cka"], 1.0, abs_tol=1e-6
                    ):
                        issues.append(
                            f"{row_label}: Retrain self linear_cka must be 1.0, "
                            f"got {scalars['linear_cka']}."
                        )

                # Validate fixed 62 class IDs, confusion matrix marginals, and 61 retained IDs.
                cm_obj = raw_row.get("confusion_matrix")
                cm_issues = _validate_confusion_matrix(
                    cm_obj,
                    raw_row.get("class_ids"),
                    target,
                    method,
                    n_retain,
                    scalars["accuracy"],
                    scalars["macro_f1"],
                    reasons,
                    row_label,
                )
                issues.extend(cm_issues)

                expected_retained_ids = set(EXPECTED_CLASS_IDS) - {target}
                per_id_acc = raw_row.get("per_identity_accuracy")
                per_id_clean: dict[str, float | None] = {}
                if not isinstance(per_id_acc, dict):
                    issues.append(f"{row_label}: per_identity_accuracy must be a dict.")
                else:
                    if set(per_id_acc.keys()) != expected_retained_ids:
                        issues.append(
                            f"{row_label}: per_identity_accuracy keys must match the exact 61 "
                            f"retained public IDs (excluding {target})."
                        )
                    for pid, acc_val in per_id_acc.items():
                        if acc_val is None:
                            if f"per_identity_accuracy.{pid}" not in reasons:
                                issues.append(
                                    f"{row_label}: null per_identity_accuracy.{pid} missing reason."
                                )
                            per_id_clean[str(pid)] = None
                        elif _is_finite_number(acc_val) and 0.0 <= float(acc_val) <= 1.0:
                            per_id_clean[str(pid)] = float(acc_val)
                        else:
                            issues.append(
                                f"{row_label}: invalid per_identity_accuracy.{pid}={acc_val!r}."
                            )
                    # Reconcile per_identity_accuracy against confusion_matrix rows.
                    if not cm_issues and set(per_id_acc.keys()) == expected_retained_ids:
                        for c_idx, cid in enumerate(EXPECTED_CLASS_IDS):
                            if cid == target:
                                continue
                            row_sum = sum(cm_obj[c_idx])
                            obs_acc = per_id_clean.get(cid)
                            if row_sum == 0:
                                if obs_acc is not None:
                                    issues.append(
                                        f"{row_label}: per_identity_accuracy.{cid} must be null "
                                        "when confusion row sum is 0."
                                    )
                            else:
                                exp_acc = cm_obj[c_idx][c_idx] / row_sum
                                if obs_acc is None or not math.isclose(
                                    obs_acc, exp_acc, abs_tol=1e-6
                                ):
                                    issues.append(
                                        f"{row_label}: per_identity_accuracy.{cid} ({obs_acc}) "
                                        f"!= confusion row accuracy ({exp_acc:.6f})."
                                    )
                        if all(v is not None for v in per_id_clean.values()):
                            if scalars["macro_accuracy"] is not None:
                                exp_ma = statistics.fmean(
                                    v for v in per_id_clean.values() if v is not None
                                )
                                if not math.isclose(
                                    scalars["macro_accuracy"], exp_ma, abs_tol=1e-6
                                ):
                                    issues.append(
                                        f"{row_label}: macro_accuracy "
                                        f"{scalars['macro_accuracy']:.6f} != mean of "
                                        f"per_identity_accuracy ({exp_ma:.6f})."
                                    )

                # Validate partition counts & cross-method consistency for the same (seed, target).
                counts = raw_row.get("counts")
                count_issues = _validate_counts(counts, n_retain, n_forget, row_label)
                issues.extend(count_issues)
                if not count_issues:
                    if target not in target_counts_ref:
                        target_counts_ref[target] = counts
                    elif target_counts_ref[target] != counts:
                        issues.append(
                            f"{row_label}: partition counts differ from other methods for {target}."
                        )

                diag_flat = _extract_diagnostics(
                    raw_row.get("diagnostics"),
                    method,
                    target,
                    n_retain,
                    n_forget,
                    counts if not count_issues else {},
                    scalars,
                    reasons,
                    row_label,
                    issues,
                )

                parsed_rows.append(
                    {
                        "seed": expected_seed,
                        "target": target,
                        "method": method,
                        "partition": partition,
                        "run_id": run_id,
                        "checkpoint_sha256": ckpt_sha,
                        "n_retain": n_retain,
                        "n_forget": n_forget,
                        **scalars,
                        **timing_clean,
                        **diag_flat,
                        "counts": counts if not count_issues else {},
                        "per_identity_accuracy": per_id_clean,
                        "confusion_matrix": raw_row.get("confusion_matrix"),
                        "class_ids": raw_row.get("class_ids"),
                        "unavailable_reasons": reasons,
                    }
                )

    # Reconcile per-row diagnostics.mia.distance_from_retrain against each target's Retrain row.
    retrain_rows_by_target = {
        r["target"]: r for r in parsed_rows if r["method"] == "retrain"
    }
    for row in parsed_rows:
        ref = retrain_rows_by_target.get(row["target"])
        if ref is None:
            continue
        r_label = f"Seed {expected_seed} {row['run_id']} ({row['target']})"
        for dk, diag_key in (
            ("mia_roc_auc", "diag_mia_dist_auc"),
            ("mia_balanced_accuracy", "diag_mia_dist_bal_acc"),
            ("mia_advantage", "diag_mia_dist_advantage"),
        ):
            mv, rv, dv = row.get(dk), ref.get(dk), row.get(diag_key)
            if mv is not None and rv is not None:
                exp_d = abs(mv - rv)
                if dv is None or not math.isclose(float(dv), exp_d, abs_tol=1e-6):
                    issues.append(
                        f"{r_label}: diagnostics.mia.distance_from_retrain[{dk!r}] ({dv}) "
                        f"!= |{mv:.6f} - {rv:.6f}| ({exp_d:.6f})."
                    )
            elif dv is not None:
                issues.append(
                    f"{r_label}: diagnostics.mia.distance_from_retrain[{dk!r}] must be null "
                    "when model or Retrain metric is null."
                )

    # 2. Verify pooled_mia.json bytes, schema, signed advantage, and summed cohort counts.
    pooled_rows: list[dict[str, Any]] = []
    expected_pooled_sha = manifest.get("pooled_mia_sha256")
    if not _is_hex64(expected_pooled_sha):
        issues.append(f"Seed {expected_seed} manifest missing valid pooled_mia_sha256.")
    if not pooled_path.is_file():
        issues.append(f"Seed {expected_seed} missing pooled_mia.json.")
    elif _is_hex64(expected_pooled_sha):
        obs_pooled_sha = sha256_file(pooled_path)
        if obs_pooled_sha != expected_pooled_sha:
            issues.append(
                f"Seed {expected_seed} pooled_mia.json SHA-256 mismatch: "
                f"observed={obs_pooled_sha} recorded={expected_pooled_sha}."
            )
        else:
            try:
                pooled_obj = json.loads(pooled_path.read_text(encoding="utf-8"))
                if pooled_obj.get("schema_version") != SCHEMA_VERSION:
                    issues.append(f"Seed {expected_seed} pooled_mia.json bad schema_version.")
                if pooled_obj.get("seed") != expected_seed:
                    issues.append(f"Seed {expected_seed} pooled_mia.json seed mismatch.")
                raw_p_rows = pooled_obj.get("rows")
                if not isinstance(raw_p_rows, list):
                    issues.append(f"Seed {expected_seed} pooled_mia.json rows must be a list.")
                else:
                    expected_mem_sum = (
                        sum(target_counts_ref[t]["train"]["forget"] for t in FINAL_TARGETS)
                        if set(target_counts_ref) == set(FINAL_TARGETS)
                        else None
                    )
                    expected_nonmem_sum = (
                        sum(target_counts_ref[t]["test"]["forget"] for t in FINAL_TARGETS)
                        if set(target_counts_ref) == set(FINAL_TARGETS)
                        else None
                    )
                    seen_methods: set[str] = set()
                    for pr in raw_p_rows:
                        if not isinstance(pr, dict):
                            issues.append(f"Seed {expected_seed} pooled_mia has non-dict row.")
                            continue
                        method = pr.get("method")
                        p_label = f"Seed {expected_seed} pooled_mia ({method})"
                        if method not in FINAL_METHODS:
                            issues.append(f"{p_label}: unexpected method.")
                            continue
                        if method in seen_methods:
                            issues.append(f"{p_label}: duplicate method.")
                            continue
                        seen_methods.add(method)

                        missing_pk = [k for k in REQUIRED_POOLED_MIA_KEYS if k not in pr]
                        if missing_pk:
                            issues.append(f"{p_label}: missing required pooled keys: {missing_pk}.")
                            continue

                        p_reasons = _validate_reasons_map(
                            pr.get("unavailable_reasons"), p_label, issues
                        )
                        n_mem = pr.get("n_members")
                        n_non = pr.get("n_nonmembers")
                        if not _is_nonneg_int(n_mem) or not _is_nonneg_int(n_non):
                            issues.append(f"{p_label}: invalid n_members/n_nonmembers.")
                        else:
                            if expected_mem_sum is not None and n_mem != expected_mem_sum:
                                issues.append(
                                    f"{p_label}: n_members {n_mem} != summed target train "
                                    f"forget count {expected_mem_sum}."
                                )
                            if expected_nonmem_sum is not None and n_non != expected_nonmem_sum:
                                issues.append(
                                    f"{p_label}: n_nonmembers {n_non} != summed target test "
                                    f"forget count {expected_nonmem_sum}."
                                )

                        p_auc = pr.get("mia_roc_auc")
                        if p_auc is None:
                            if "mia_roc_auc" not in p_reasons:
                                issues.append(f"{p_label}: null mia_roc_auc missing reason.")
                        elif not _is_finite_number(p_auc) or not (0.0 <= float(p_auc) <= 1.0):
                            issues.append(f"{p_label}: invalid mia_roc_auc={p_auc!r}.")
                            p_auc = None
                        else:
                            p_auc = float(p_auc)

                        p_ba = pr.get("mia_balanced_accuracy")
                        if p_ba is None:
                            if "mia_balanced_accuracy" not in p_reasons:
                                issues.append(
                                    f"{p_label}: null mia_balanced_accuracy missing reason."
                                )
                        elif not _is_finite_number(p_ba) or not (0.0 <= float(p_ba) <= 1.0):
                            issues.append(f"{p_label}: invalid mia_balanced_accuracy={p_ba!r}.")
                            p_ba = None
                        else:
                            p_ba = float(p_ba)

                        p_adv = pr.get("mia_advantage")
                        if p_adv is None:
                            if "mia_advantage" not in p_reasons:
                                issues.append(f"{p_label}: null mia_advantage missing reason.")
                        elif not _is_finite_number(p_adv) or not (-1.0 <= float(p_adv) <= 1.0):
                            issues.append(f"{p_label}: invalid mia_advantage={p_adv!r}.")
                            p_adv = None
                        else:
                            p_adv = float(p_adv)

                        if p_ba is not None and p_adv is not None:
                            if not math.isclose(p_adv, 2.0 * p_ba - 1.0, abs_tol=1e-6):
                                issues.append(
                                    f"{p_label}: signed mia_advantage {p_adv:.6f} != "
                                    f"2*mia_balanced_accuracy - 1."
                                )

                        p_conf_clean: dict[str, int] = {}
                        raw_p_conf = pr.get("confusion")
                        if raw_p_conf is None:
                            if "confusion" not in p_reasons:
                                issues.append(f"{p_label}: null confusion missing reason.")
                        elif _is_nonneg_int(n_mem) and _is_nonneg_int(n_non):
                            checked = _reconcile_binary_confusion(
                                raw_p_conf, n_mem, n_non, p_ba, p_label, issues
                            )
                            if checked is not None:
                                p_conf_clean = checked

                        raw_dist = pr.get("distance_from_retrain")
                        dist: dict[str, Any] = {}
                        if not isinstance(raw_dist, dict) or set(raw_dist.keys()) != set(
                            MIA_DISTANCE_KEYS
                        ):
                            issues.append(
                                f"{p_label}: distance_from_retrain must have exact keys "
                                f"{list(MIA_DISTANCE_KEYS)}."
                            )
                        else:
                            dist = raw_dist
                            for dk in MIA_DISTANCE_KEYS:
                                dv = raw_dist[dk]
                                if dv is None:
                                    if f"mia_distance.{dk}" not in p_reasons:
                                        issues.append(
                                            f"{p_label}: null distance_from_retrain[{dk!r}] "
                                            f"missing mia_distance.{dk} reason."
                                        )
                                elif not _is_finite_number(dv) or float(dv) < 0.0:
                                    issues.append(
                                        f"{p_label}: invalid distance_from_retrain[{dk!r}]={dv!r}."
                                    )

                        pooled_rows.append(
                            {
                                "seed": expected_seed,
                                "method": method,
                                "n_members": n_mem,
                                "n_nonmembers": n_non,
                                "mia_roc_auc": p_auc,
                                "mia_balanced_accuracy": p_ba,
                                "mia_advantage": p_adv,
                                "tp": p_conf_clean.get("tp"),
                                "fp": p_conf_clean.get("fp"),
                                "tn": p_conf_clean.get("tn"),
                                "fn": p_conf_clean.get("fn"),
                                "dist_mia_roc_auc": dist.get("mia_roc_auc"),
                                "dist_mia_balanced_accuracy": dist.get("mia_balanced_accuracy"),
                                "dist_mia_advantage": dist.get("mia_advantage"),
                                "unavailable_reasons": p_reasons,
                            }
                        )
                    # Reconcile pooled distance_from_retrain against seed's pooled Retrain.
                    p_ref = next((r for r in pooled_rows if r["method"] == "retrain"), None)
                    if p_ref is not None:
                        for pr in pooled_rows:
                            for dk, dcol in (
                                ("mia_roc_auc", "dist_mia_roc_auc"),
                                ("mia_balanced_accuracy", "dist_mia_balanced_accuracy"),
                                ("mia_advantage", "dist_mia_advantage"),
                            ):
                                if (
                                    pr[dk] is not None
                                    and p_ref[dk] is not None
                                    and pr[dcol] is not None
                                ):
                                    exp_gap = abs(pr[dk] - p_ref[dk])
                                    if not math.isclose(pr[dcol], exp_gap, abs_tol=1e-6):
                                        issues.append(
                                            f"Seed {expected_seed} pooled_mia ({pr['method']}): "
                                            f"distance_from_retrain.{dk} {pr[dcol]:.6f} != "
                                            f"|{pr[dk]:.6f} - {p_ref[dk]:.6f}| ({exp_gap:.6f})."
                                        )
                    if seen_methods != set(FINAL_METHODS):
                        issues.append(
                            f"Seed {expected_seed} pooled_mia missing methods: "
                            f"{sorted(set(FINAL_METHODS) - seen_methods)}."
                        )
            except Exception as exc:
                issues.append(f"Seed {expected_seed} failed to parse pooled_mia.json: {exc}")

    missing_rows = sorted(expected_row_keys - seen_row_keys)
    if missing_rows:
        issues.append(f"Seed {expected_seed} missing {len(missing_rows)} test evaluation row(s).")
    if len(unique_runs) != EXPECTED_RUNS_PER_SEED:
        issues.append(
            f"Seed {expected_seed} has {len(unique_runs)}/{EXPECTED_RUNS_PER_SEED} unique runs."
        )

    retrain_targets = {r["target"] for r in parsed_rows if r["method"] == "retrain"}
    if retrain_targets != set(FINAL_TARGETS):
        issues.append(
            f"Seed {expected_seed} missing paired Retrain reference for targets: "
            f"{sorted(set(FINAL_TARGETS) - retrain_targets)}."
        )

    is_complete = (
        status == "complete"
        and not issues
        and len(unique_runs) == EXPECTED_RUNS_PER_SEED
        and len(parsed_rows) == EXPECTED_ROWS_PER_SEED
        and len(pooled_rows) == EXPECTED_POOLED_MIA_PER_SEED
    )

    return {
        "seed": expected_seed,
        "seed_dir": str(seed_root),
        "present": True,
        "manifest_valid": True,
        "campaign_id": campaign_id,
        "eval_campaign_id": eval_campaign_id,
        "training_commit": t_commit,
        "eval_commit": e_commit,
        "split_sha256": split_sha,
        "config_hashes": cfg_hashes if isinstance(cfg_hashes, dict) else None,
        "status": status,
        "is_complete": is_complete,
        "run_count": len(unique_runs),
        "row_count": len(parsed_rows),
        "rows": parsed_rows,
        "unique_runs": list(unique_runs.values()),
        "pooled_mia_rows": pooled_rows,
        "target_counts": target_counts_ref,
        "issues": issues,
    }


def _attach_reference_differences(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute paired-Retrain reference differences per (seed, target)."""
    retrain_by_st = {(r["seed"], r["target"]): r for r in rows if r["method"] == "retrain"}
    enriched: list[dict[str, Any]] = []
    for row in rows:
        ref = retrain_by_st.get((row["seed"], row["target"]))
        diffs: dict[str, float | None] = {k: None for k in REFERENCE_DIFF_METRICS}
        if ref is not None:
            if row["macro_f1"] is not None and ref["macro_f1"] is not None:
                diffs["delta_macro_f1_vs_retrain"] = row["macro_f1"] - ref["macro_f1"]
            if row["accuracy"] is not None and ref["accuracy"] is not None:
                diffs["delta_accuracy_vs_retrain"] = row["accuracy"] - ref["accuracy"]
            if row["reject_rate"] is not None and ref["reject_rate"] is not None:
                delta_rr = row["reject_rate"] - ref["reject_rate"]
                diffs["delta_reject_rate_vs_retrain"] = delta_rr
                diffs["abs_diff_reject_rate_vs_retrain"] = abs(delta_rr)
            if row["probe_roc_auc"] is not None and ref["probe_roc_auc"] is not None:
                diffs["delta_probe_roc_auc_vs_retrain"] = (
                    row["probe_roc_auc"] - ref["probe_roc_auc"]
                )
            if row["mia_roc_auc"] is not None and ref["mia_roc_auc"] is not None:
                diffs["abs_diff_mia_roc_auc_vs_retrain"] = abs(
                    row["mia_roc_auc"] - ref["mia_roc_auc"]
                )
            if (
                row["mia_balanced_accuracy"] is not None
                and ref["mia_balanced_accuracy"] is not None
            ):
                diffs["abs_diff_mia_balanced_accuracy_vs_retrain"] = abs(
                    row["mia_balanced_accuracy"] - ref["mia_balanced_accuracy"]
                )
            if row["mia_advantage"] is not None and ref["mia_advantage"] is not None:
                diffs["abs_diff_mia_advantage_vs_retrain"] = abs(
                    row["mia_advantage"] - ref["mia_advantage"]
                )
            if row["compute_seconds"] > 0 and ref["compute_seconds"] > 0:
                diffs["speedup_compute_vs_retrain"] = (
                    ref["compute_seconds"] / row["compute_seconds"]
                )
        enriched.append({**row, **diffs})
    return enriched


def audit_final_evaluation(
    eval_root: Path,
    *,
    expected_training_commit: str,
    expected_eval_commit: str,
    expected_eval_campaign_id: str | None = None,
    expected_seeds: tuple[int, ...] = FINAL_SEEDS,
    expected_split_sha256: str | None = None,
    expected_config_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Audit all seed subtrees under PRIVATE_EVAL_ROOT and exclude invalid seeds."""
    if not _is_hex40(expected_training_commit):
        raise ValueError(f"Invalid expected_training_commit: {expected_training_commit!r}")
    if not _is_hex40(expected_eval_commit):
        raise ValueError(f"Invalid expected_eval_commit: {expected_eval_commit!r}")

    root = Path(eval_root).resolve()
    seed_reports: dict[int, dict[str, Any]] = {}
    all_issues: list[str] = []

    for seed in expected_seeds:
        sr = load_and_audit_eval_seed(
            root / f"seed_{seed}",
            expected_seed=seed,
            expected_training_commit=expected_training_commit,
            expected_eval_commit=expected_eval_commit,
            expected_eval_campaign_id=expected_eval_campaign_id,
            expected_split_sha256=expected_split_sha256,
            expected_config_hashes=expected_config_hashes,
        )
        seed_reports[seed] = sr
        all_issues.extend(sr["issues"])

    # Enforce cross-seed consistency of eval_campaign_id, campaign_id, split_sha256, config_hashes.
    valid_seed_ids = [s for s in expected_seeds if seed_reports[s]["is_complete"]]
    if len(valid_seed_ids) >= 2:
        for field_name in ("eval_campaign_id", "campaign_id", "split_sha256"):
            values = {seed_reports[s][field_name] for s in valid_seed_ids}
            if len(values) > 1:
                msg = f"Inconsistent {field_name} across seeds {valid_seed_ids}: {sorted(values)}."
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
        # Verify identical partition counts for every target across all seeds.
        for target in FINAL_TARGETS:
            count_digests = {
                sha256(
                    canonical_json_bytes(seed_reports[s].get("target_counts", {}).get(target))
                ).hexdigest()
                for s in valid_seed_ids
            }
            if len(count_digests) > 1:
                msg = f"Inconsistent partition counts for {target} across seeds {valid_seed_ids}."
                all_issues.append(msg)
                for s in valid_seed_ids:
                    seed_reports[s]["is_complete"] = False
                    seed_reports[s]["issues"].append(msg)

    complete_seeds = [s for s in expected_seeds if seed_reports[s]["is_complete"]]
    missing_seeds = [s for s in expected_seeds if not seed_reports[s]["present"]]
    excluded_seeds = [s for s in expected_seeds if s not in complete_seeds]
    incomplete_seeds = [
        s
        for s in expected_seeds
        if seed_reports[s]["present"] and not seed_reports[s]["is_complete"]
    ]

    valid_rows: list[dict[str, Any]] = []
    valid_pooled: list[dict[str, Any]] = []
    unique_runs: dict[str, dict[str, Any]] = {}
    cross_seed_collisions: list[str] = []

    for seed in complete_seeds:
        sr = seed_reports[seed]
        valid_rows.extend(sr["rows"])
        valid_pooled.extend(sr["pooled_mia_rows"])
        for run in sr["unique_runs"]:
            rid = run["run_id"]
            if rid in unique_runs:
                cross_seed_collisions.append(rid)
                all_issues.append(f"Duplicate run_id across seeds: {rid}.")
            else:
                unique_runs[rid] = run

    enriched_rows = _attach_reference_differences(
        sorted(
            valid_rows,
            key=lambda r: (
                r["seed"],
                FINAL_TARGETS.index(r["target"]),
                FINAL_METHODS.index(r["method"]),
            ),
        )
    )

    unique_list = list(unique_runs.values())
    timing_totals = {
        "unique_runs": len(unique_list),
        "total_compute_seconds": round(sum(r["compute_seconds"] for r in unique_list), 6),
        "total_mask_seconds": round(sum(r["mask_seconds"] for r in unique_list), 6),
        "total_elapsed_seconds": round(sum(r["elapsed_seconds"] for r in unique_list), 6),
        "total_evaluation_seconds": round(sum(r["evaluation_seconds"] for r in unique_list), 6),
    }

    expected_runs = len(expected_seeds) * EXPECTED_RUNS_PER_SEED
    expected_rows = len(expected_seeds) * EXPECTED_ROWS_PER_SEED
    expected_pooled = len(expected_seeds) * EXPECTED_POOLED_MIA_PER_SEED
    is_complete = (
        len(complete_seeds) == len(expected_seeds)
        and not excluded_seeds
        and not cross_seed_collisions
        and len(unique_list) == expected_runs
        and len(enriched_rows) == expected_rows
        and len(valid_pooled) == expected_pooled
        and not all_issues
    )

    first_valid = seed_reports[complete_seeds[0]] if complete_seeds else None
    return {
        "eval_root": str(root),
        "partition": "test",
        "training_commit": expected_training_commit,
        "eval_commit": expected_eval_commit,
        "campaign_id": first_valid["campaign_id"] if first_valid else None,
        "eval_campaign_id": first_valid["eval_campaign_id"] if first_valid else None,
        "split_sha256": first_valid["split_sha256"] if first_valid else None,
        "config_hashes": first_valid["config_hashes"] if first_valid else None,
        "expected_seeds": list(expected_seeds),
        "complete_seeds": complete_seeds,
        "incomplete_seeds": incomplete_seeds,
        "missing_seeds": missing_seeds,
        "excluded_seeds": excluded_seeds,
        "is_complete": is_complete,
        "report_tier": "complete" if is_complete else "partial_diagnostics",
        "total_unique_runs": len(unique_list),
        "expected_total_runs": expected_runs,
        "total_rows": len(enriched_rows),
        "expected_total_rows": expected_rows,
        "total_pooled_mia_rows": len(valid_pooled),
        "timing_totals": timing_totals,
        "seed_reports": seed_reports,
        "rows": enriched_rows,
        "unique_runs": unique_list,
        "pooled_mia_rows": valid_pooled,
        "issues": all_issues,
    }


def _aggregate_per_target(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["target"], row["method"])].append(row)

    out: list[dict[str, Any]] = []
    for target in FINAL_TARGETS:
        for method in FINAL_METHODS:
            items = grouped.get((target, method), [])
            if not items:
                continue
            entry: dict[str, Any] = {
                "partition": "test",
                "target": target,
                "method": method,
                "is_reference_method": method == "retrain",
                "n_seeds": len(items),
                "n_retain": items[0]["n_retain"],
                "n_forget": items[0]["n_forget"],
            }
            for col in (*SCALAR_METRICS, *REFERENCE_DIFF_METRICS, "target_top1_rate"):
                vals = [r[col] for r in items if r.get(col) is not None]
                mean_v, sd_v = _mean_and_sample_sd(vals)
                entry[f"{col}_mean"] = mean_v
                entry[f"{col}_sd"] = sd_v
                entry[f"{col}_n_available"] = len(vals)
            for tcol in REQUIRED_TIMING_KEYS:
                vals = [r[tcol] for r in items if r.get(tcol) is not None]
                mean_v, sd_v = _mean_and_sample_sd(vals)
                entry[f"{tcol}_mean"] = mean_v
                entry[f"{tcol}_sd"] = sd_v
            out.append(entry)
    return out


def _aggregate_across_seeds(
    rows: list[dict[str, Any]],
    unique_runs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Equal-weight within-seed means -> mean ± sample SD (ddof=1) across seed means.

    Applies the same per-seed-mean aggregation rule to deduplicated unique-run
    timings so target variation never inflates across-seed timing uncertainty.
    """
    by_ms: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_ms[(row["method"], row["seed"])].append(row)

    runs_by_ms: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    runs_by_m: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in unique_runs:
        runs_by_ms[(run["method"], run["seed"])].append(run)
        runs_by_m[run["method"]].append(run)

    out: list[dict[str, Any]] = []
    for method in FINAL_METHODS:
        m_rows = [r for r in rows if r["method"] == method]
        if not m_rows:
            continue
        seeds_present = sorted({r["seed"] for r in m_rows})
        u_runs = runs_by_m.get(method, [])
        entry: dict[str, Any] = {
            "partition": "test",
            "method": method,
            "is_reference_method": method == "retrain",
            "n_seeds": len(seeds_present),
            "n_target_seed_rows": len(m_rows),
            "unique_runs": len(u_runs),
            "n_retain_values": ";".join(str(v) for v in sorted({r["n_retain"] for r in m_rows})),
            "n_forget_values": ";".join(str(v) for v in sorted({r["n_forget"] for r in m_rows})),
        }
        for col in (*SCALAR_METRICS, *REFERENCE_DIFF_METRICS, "target_top1_rate"):
            per_seed_means: list[float] = []
            avail_rows = 0
            for seed in seeds_present:
                vals = [r[col] for r in by_ms[(method, seed)] if r.get(col) is not None]
                avail_rows += len(vals)
                if vals:
                    per_seed_means.append(statistics.fmean(vals))
            mean_v, sd_v = _mean_and_sample_sd(per_seed_means)
            entry[f"{col}_mean"] = mean_v
            entry[f"{col}_sd"] = sd_v
            entry[f"{col}_n_seeds_available"] = len(per_seed_means)
            entry[f"{col}_n_rows_available"] = avail_rows

        # Across-seed timing uncertainty uses the three per-seed means after run_id deduplication.
        for tcol in REQUIRED_TIMING_KEYS:
            seed_timing_means: list[float] = []
            for seed in seeds_present:
                s_vals = [
                    r[tcol] for r in runs_by_ms[(method, seed)] if r.get(tcol) is not None
                ]
                if s_vals:
                    seed_timing_means.append(statistics.fmean(s_vals))
            mean_v, sd_v = _mean_and_sample_sd(seed_timing_means)
            entry[f"{tcol}_mean"] = mean_v
            entry[f"{tcol}_sd"] = sd_v
            entry[f"{tcol}_total"] = round(
                sum(r[tcol] for r in u_runs if r.get(tcol) is not None), 6
            )
        out.append(entry)
    return out


def _aggregate_pooled_mia(pooled_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate pooled MIA AUC, balanced accuracy, signed advantage, and paired gaps."""
    retrain_by_seed = {r["seed"]: r for r in pooled_rows if r["method"] == "retrain"}
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pooled_rows:
        by_method[row["method"]].append(row)

    out: list[dict[str, Any]] = []
    for method in FINAL_METHODS:
        items = by_method.get(method, [])
        if not items:
            continue
        entry: dict[str, Any] = {
            "partition": "test",
            "method": method,
            "is_reference_method": method == "retrain",
            "n_seeds": len(items),
            "n_members_per_seed": ";".join(str(v) for v in sorted({r["n_members"] for r in items})),
            "n_nonmembers_per_seed": ";".join(
                str(v) for v in sorted({r["n_nonmembers"] for r in items})
            ),
        }
        for mkey in ("mia_roc_auc", "mia_balanced_accuracy", "mia_advantage"):
            vals = [r[mkey] for r in items if r.get(mkey) is not None]
            mean_v, sd_v = _mean_and_sample_sd(vals)
            entry[f"pooled_{mkey}_mean"] = mean_v
            entry[f"pooled_{mkey}_sd"] = sd_v
            entry[f"pooled_{mkey}_n_seeds_available"] = len(vals)

            gaps: list[float] = []
            for r in items:
                ref = retrain_by_seed.get(r["seed"])
                if r.get(mkey) is not None and ref is not None and ref.get(mkey) is not None:
                    gaps.append(abs(r[mkey] - ref[mkey]))
            g_mean, g_sd = _mean_and_sample_sd(gaps)
            entry[f"abs_diff_{mkey}_vs_retrain_mean"] = g_mean
            entry[f"abs_diff_{mkey}_vs_retrain_sd"] = g_sd
        out.append(entry)
    return out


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
                    formatted[key] = _fmt_num(val, 6)
                elif val is None:
                    formatted[key] = ""
                else:
                    formatted[key] = val
            writer.writerow(formatted)
    return sha256_file(path)


def _export_target_score_histograms(rows: list[dict[str, Any]], out_dir: Path) -> Path:
    """Export all ten target-score bin counts and edges per (seed, target, method)."""
    out_rows: list[dict[str, Any]] = []
    for row in rows:
        hist = row.get("target_score_histogram")
        edges = row.get("target_score_bin_edges")
        available = isinstance(hist, list) and len(hist) == 10 and isinstance(edges, list)
        reason = (row.get("unavailable_reasons") or {}).get("target_scores", "")
        entry: dict[str, Any] = {
            "partition": "test",
            "seed": row["seed"],
            "target": row["target"],
            "method": row["method"],
            "run_id": row["run_id"],
            "n_forget": row["n_forget"],
            "available": available,
            "unavailable_reason": "" if available else reason,
            "mean": row.get("target_score_mean") if available else None,
            "median": row.get("target_score_median") if available else None,
            "min": row.get("target_score_min") if available else None,
            "max": row.get("target_score_max") if available else None,
            "bin_edges": ";".join(f"{e:.1f}" for e in edges) if available else "",
        }
        for b_idx in range(10):
            entry[f"bin_{b_idx}"] = hist[b_idx] if available else None
        out_rows.append(entry)

    path = out_dir / "target_score_histograms.csv"
    _write_csv(
        path,
        [
            "partition",
            "seed",
            "target",
            "method",
            "run_id",
            "n_forget",
            "available",
            "unavailable_reason",
            "mean",
            "median",
            "min",
            "max",
            "bin_edges",
            *[f"bin_{i}" for i in range(10)],
        ],
        out_rows,
    )
    return path


def _export_forget_top1_confusion(rows: list[dict[str, Any]], out_dir: Path) -> Path:
    """Export forget-image raw top-1 counts by predicted retained ID (distinct from accepted)."""
    out_rows: list[dict[str, Any]] = []
    for row in rows:
        f_counts = row.get("forget_top1_counts") or {}
        raw_t_rate = row.get("target_top1_rate")
        raw_t_count = row.get("raw_target_top1_count")
        raw_t_reason = (row.get("unavailable_reasons") or {}).get("target_top1_rate", "")
        entry: dict[str, Any] = {
            "partition": "test",
            "seed": row["seed"],
            "target": row["target"],
            "method": row["method"],
            "run_id": row["run_id"],
            "n_forget": row["n_forget"],
            "raw_target_top1_count": raw_t_count,
            "raw_target_top1_rate": raw_t_rate,
            "raw_target_unavailable_reason": "" if raw_t_rate is not None else raw_t_reason,
            "retained_top1_sum": row.get("forget_top1_counts_total"),
        }
        for cid in EXPECTED_CLASS_IDS:
            entry[cid] = None if cid == row["target"] else f_counts.get(cid)
        out_rows.append(entry)

    path = out_dir / "forget_top1_confusion.csv"
    _write_csv(
        path,
        [
            "partition",
            "seed",
            "target",
            "method",
            "run_id",
            "n_forget",
            "raw_target_top1_count",
            "raw_target_top1_rate",
            "raw_target_unavailable_reason",
            "retained_top1_sum",
            *EXPECTED_CLASS_IDS,
        ],
        out_rows,
    )
    return path


def _export_missingness_summary(
    rows: list[dict[str, Any]],
    pooled_rows: list[dict[str, Any]],
    out_dir: Path,
) -> Path:
    """Export explicit field-specific missingness without private examples."""
    records: list[dict[str, Any]] = []
    for row in rows:
        for field_name, reason in sorted((row.get("unavailable_reasons") or {}).items()):
            records.append(
                {
                    "scope": "target_test_row",
                    "seed": row["seed"],
                    "target": row["target"],
                    "method": row["method"],
                    "field": field_name,
                    "reason": reason,
                }
            )
    for pr in pooled_rows:
        for field_name, reason in sorted((pr.get("unavailable_reasons") or {}).items()):
            records.append(
                {
                    "scope": "pooled_mia_row",
                    "seed": pr["seed"],
                    "target": "POOLED",
                    "method": pr["method"],
                    "field": field_name,
                    "reason": reason,
                }
            )
    path = out_dir / "missingness_summary.csv"
    _write_csv(path, ["scope", "seed", "target", "method", "field", "reason"], records)
    return path


def _export_confusion_artifacts(
    rows: list[dict[str, Any]],
    out_dir: Path,
) -> tuple[Path, list[Path]]:
    """Export per-row retained confusion summaries and aggregated 62-class matrices."""
    cm_dir = out_dir / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    agg_matrices: dict[str, tuple[list[str], list[list[int]]]] = {}

    for row in rows:
        cm = row.get("confusion_matrix")
        cids = row.get("class_ids")
        if not isinstance(cm, list) or not isinstance(cids, list):
            continue
        target_idx = cids.index(row["target"]) if row["target"] in cids else -1
        n = len(cids)
        correct = sum(cm[i][i] for i in range(n))
        target_mis = (
            sum(cm[i][target_idx] for i in range(n) if i != target_idx) if target_idx >= 0 else 0
        )
        total = sum(sum(r) for r in cm)
        other_mis = total - correct - target_mis
        summary_rows.append(
            {
                "partition": "test",
                "seed": row["seed"],
                "target": row["target"],
                "method": row["method"],
                "n_retain": total,
                "correct_count": correct,
                "target_misclassified_count": target_mis,
                "other_misclassified_count": other_mis,
                "target_misclassified_rate": target_mis / total if total else None,
            }
        )

        method = row["method"]
        if method not in agg_matrices:
            agg_matrices[method] = (list(cids), [[0] * n for _ in range(n)])
        ref_ids, mat = agg_matrices[method]
        if ref_ids == cids:
            for i in range(n):
                for j in range(n):
                    mat[i][j] += cm[i][j]

    summary_csv = out_dir / "confusion_summary.csv"
    _write_csv(
        summary_csv,
        [
            "partition",
            "seed",
            "target",
            "method",
            "n_retain",
            "correct_count",
            "target_misclassified_count",
            "other_misclassified_count",
            "target_misclassified_rate",
        ],
        summary_rows,
    )

    matrix_paths: list[Path] = []
    for method in FINAL_METHODS:
        if method not in agg_matrices:
            continue
        cids, mat = agg_matrices[method]
        m_path = cm_dir / f"confusion_{method}_aggregate.csv"
        with m_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["true_public_id", *cids])
            for cid, mrow in zip(cids, mat, strict=True):
                writer.writerow([cid, *mrow])
        matrix_paths.append(m_path)

    return summary_csv, matrix_paths


def _export_per_identity_accuracy(rows: list[dict[str, Any]], out_dir: Path) -> Path:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        for pid, acc in (row.get("per_identity_accuracy") or {}).items():
            if acc is not None:
                grouped[(row["method"], pid)].append(acc)
    all_pids = sorted({pid for _, pid in grouped})
    out_rows: list[dict[str, Any]] = []
    for method in FINAL_METHODS:
        for pid in all_pids:
            vals = grouped.get((method, pid), [])
            if not vals:
                continue
            mean_v, sd_v = _mean_and_sample_sd(vals)
            out_rows.append(
                {
                    "partition": "test",
                    "method": method,
                    "public_id": pid,
                    "n_evals": len(vals),
                    "accuracy_mean": mean_v,
                    "accuracy_sd": sd_v,
                }
            )
    path = out_dir / "per_identity_accuracy_summary.csv"
    _write_csv(
        path,
        ["partition", "method", "public_id", "n_evals", "accuracy_mean", "accuracy_sd"],
        out_rows,
    )
    return path


def _sample_label(rows: list[dict[str, Any]]) -> str:
    ret = sorted({r["n_retain"] for r in rows})
    fgt = sorted({r["n_forget"] for r in rows})
    r_s = f"{ret[0]}..{ret[-1]}" if len(ret) > 1 else (str(ret[0]) if ret else "?")
    f_s = f"{fgt[0]}..{fgt[-1]}" if len(fgt) > 1 else (str(fgt[0]) if fgt else "?")
    return f"Holdout Test Partition Only (n_retain={r_s}, n_forget={f_s})"


def _is_synthetic_report(audit: dict[str, Any], synthetic_banner: bool | None) -> bool:
    if synthetic_banner is not None:
        return bool(synthetic_banner)
    eval_cid = str(audit.get("eval_campaign_id") or "").lower()
    eval_sha = str(audit.get("eval_commit") or "").lower()
    return ("synth" in eval_cid) or (len(eval_sha) == 40 and len(set(eval_sha)) == 1)


def _render_final_graphs(
    audit: dict[str, Any],
    across: list[dict[str, Any]],
    pooled_summary: list[dict[str, Any]],
    graphs_dir: Path,
    *,
    synthetic_banner: bool | None = None,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    graphs_dir.mkdir(parents=True, exist_ok=True)
    rows = audit["rows"]
    if not rows:
        return []

    is_synthetic = _is_synthetic_report(audit, synthetic_banner)
    synth_prefix = "[SYNTHETIC — NOT OFFICIAL] " if is_synthetic else ""

    n_done = len(audit["complete_seeds"])
    n_exp = len(audit["expected_seeds"])
    status_tag = (
        f"COMPLETE ({n_done}/{n_exp} seeds, {audit['total_unique_runs']} runs)"
        if audit["is_complete"]
        else f"PARTIAL DIAGNOSTICS ({n_done}/{n_exp} valid seeds; invalid excluded)"
    )
    sample_tag = _sample_label(rows)
    rev_tag = f"train={audit['training_commit'][:7]} | eval={audit['eval_commit'][:7]}"
    generated: list[str] = []

    methods = [r["method"] for r in across]
    m_labels = [METHOD_DISPLAY_LABELS[m] for m in methods]
    m_colors = [METHOD_COLORS[m] for m in methods]
    x_pos = list(range(len(methods)))

    def _bar_metric(
        ax: Any,
        rows_src: list[dict[str, Any]],
        mean_key: str,
        sd_key: str,
        title: str,
        ylim: tuple[float, float] = (0.0, 1.05),
    ) -> None:
        by_m = {r["method"]: r for r in rows_src}
        for idx, method in enumerate(methods):
            rec = by_m.get(method, {})
            mean_v = rec.get(mean_key)
            sd_v = rec.get(sd_key)
            if mean_v is None:
                continue
            ax.bar(
                idx,
                mean_v,
                yerr=sd_v if sd_v is not None else None,
                capsize=4 if sd_v is not None else 0,
                color=METHOD_COLORS[method],
            )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(m_labels, rotation=22, ha="right", fontsize=8)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", alpha=0.3)

    # 1. Forgetting outcomes on forget test set (F)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    _bar_metric(
        axes[0], across, "target_rate_mean", "target_rate_sd", "Target Recognition Rate (F)"
    )
    _bar_metric(
        axes[1], across, "reject_rate_mean", "reject_rate_sd", "Unknown Rejection Rate (F)"
    )
    _bar_metric(
        axes[2], across, "other_share_mean", "other_share_sd", "Other-Identity Share (F)"
    )
    fig.suptitle(
        f"{synth_prefix}Phase 3 Final Evaluation — Forgetting Outcomes "
        f"(Mean ± Sample SD, ddof=1) [{status_tag}]\n"
        f"{sample_tag} | {rev_tag}",
        fontsize=10.2,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))
    p1 = graphs_dir / "01_forgetting_outcomes_by_target_seed.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    generated.append(str(p1))

    # 2. Retention metrics on retained test set (R)
    fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.5))
    _bar_metric(axes[0], across, "accuracy_mean", "accuracy_sd", "Retained Top-1 Accuracy (R)")
    _bar_metric(
        axes[1], across, "macro_accuracy_mean", "macro_accuracy_sd", "Macro Accuracy (61 cls)"
    )
    _bar_metric(axes[2], across, "macro_f1_mean", "macro_f1_sd", "Retained Macro-F1 (61 cls)")
    _bar_metric(
        axes[3],
        across,
        "retain_reject_rate_mean",
        "retain_reject_rate_sd",
        "Retain Rejection Rate",
    )
    fig.suptitle(
        f"{synth_prefix}Phase 3 Final Evaluation — Retained-Identity Utility "
        f"(Mean ± Sample SD) [{status_tag}]\n"
        f"{sample_tag} | {rev_tag}",
        fontsize=10.2,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))
    p2 = graphs_dir / "02_retention_metrics_across_seeds.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    generated.append(str(p2))

    # 3. Reference similarity: Retained-class agreement & Centered Linear CKA
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    _bar_metric(
        axes[0],
        across,
        "retained_agreement_mean",
        "retained_agreement_sd",
        "Retained Agreement w/ Retrain (Retrain=1 ref check)",
    )
    _bar_metric(
        axes[1],
        across,
        "linear_cka_mean",
        "linear_cka_sd",
        "Centered Linear CKA avgpool (Retrain=1 ref check)",
    )
    fig.suptitle(
        f"{synth_prefix}Phase 3 Final Evaluation — Reference Similarity to Paired Retrain "
        f"[{status_tag}]\n"
        f"{sample_tag} | Self-comparisons shown as reference checks only | {rev_tag}",
        fontsize=9.8,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.86))
    p3 = graphs_dir / "03_reference_similarity_agreement_cka.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    generated.append(str(p3))

    # 4. Frozen-backbone linear probe (probe-fitted, test-evaluated)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    _bar_metric(axes[0], across, "probe_roc_auc_mean", "probe_roc_auc_sd", "Linear Probe ROC-AUC")
    axes[0].axhline(0.5, color="#333333", linestyle="--", linewidth=1.0, label="Chance (0.50)")
    axes[0].legend(frameon=False, fontsize=8)
    _bar_metric(
        axes[1],
        across,
        "probe_balanced_accuracy_mean",
        "probe_balanced_accuracy_sd",
        "Linear Probe Balanced Accuracy",
    )
    axes[1].axhline(0.5, color="#333333", linestyle="--", linewidth=1.0, label="Chance (0.50)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle(
        f"{synth_prefix}Phase 3 Final Evaluation — Linear Probe Representation Check "
        f"[{status_tag}]\n"
        f"Fit on Probe Partition, Evaluated on Disjoint Test Partition | {rev_tag}",
        fontsize=10.0,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.86))
    p4 = graphs_dir / "04_linear_probe_representation_leakage.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    generated.append(str(p4))

    # 5. Exploratory Membership Inference: signed advantage in [-1, 1] + pooled AUC & signed adv
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.7))
    _bar_metric(axes[0], across, "mia_roc_auc_mean", "mia_roc_auc_sd", "Per-Target MIA ROC-AUC")
    axes[0].axhline(0.5, color="#333333", linestyle="--", linewidth=1.0)
    _bar_metric(
        axes[1],
        pooled_summary,
        "pooled_mia_roc_auc_mean",
        "pooled_mia_roc_auc_sd",
        "Pooled MIA ROC-AUC (pooled_mia.json)",
    )
    axes[1].axhline(0.5, color="#333333", linestyle="--", linewidth=1.0)
    _bar_metric(
        axes[2],
        across,
        "mia_advantage_mean",
        "mia_advantage_sd",
        "Per-Target Signed Advantage (2·BA - 1)",
        ylim=(-1.05, 1.05),
    )
    axes[2].axhline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    _bar_metric(
        axes[3],
        pooled_summary,
        "pooled_mia_advantage_mean",
        "pooled_mia_advantage_sd",
        "Pooled Signed Advantage (2·BA - 1)",
        ylim=(-1.05, 1.05),
    )
    axes[3].axhline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    fig.suptitle(
        f"{synth_prefix}Phase 3 Final Evaluation — Exploratory Membership Inference "
        f"[{status_tag}]\n"
        f"Signed advantage = TPR - FPR = 2·BalAcc - 1 in [-1, 1]; Retrain uses reference cohorts | "
        f"{rev_tag}",
        fontsize=9.8,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.86))
    p5 = graphs_dir / "05_membership_inference_exploratory.png"
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    generated.append(str(p5))

    # 6. Efficiency: across-seed mean ± SD of per-seed deduplicated run means + SalUn mask marker
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for idx, r in enumerate(across):
        c_m, c_sd = r.get("compute_seconds_mean"), r.get("compute_seconds_sd")
        if c_m is not None:
            axes[0].bar(
                idx,
                c_m,
                yerr=c_sd if c_sd is not None else None,
                capsize=4 if c_sd is not None else 0,
                color=m_colors[idx],
            )
    for idx, r in enumerate(across):
        if r.get("method") == "salun" and r.get("mask_seconds_mean") is not None:
            m_val = float(r["mask_seconds_mean"])
            axes[0].scatter(
                [idx],
                [m_val],
                marker="D",
                s=55,
                color="#D55E00",
                edgecolor="white",
                linewidth=0.8,
                zorder=5,
                label=f"SalUn Mask Subset ({m_val:.2f}s)",
            )
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(m_labels, rotation=22, ha="right", fontsize=8)
    axes[0].set_ylabel("Seconds per Unique Run (Mean ± Seed SD)")
    axes[0].set_title("Synchronized Training/Unlearning Compute")
    axes[0].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    width = 0.36
    elap = [
        r["elapsed_seconds_mean"] if r.get("elapsed_seconds_mean") is not None else float("nan")
        for r in across
    ]
    ev_t = [
        r["evaluation_seconds_mean"]
        if r.get("evaluation_seconds_mean") is not None
        else float("nan")
        for r in across
    ]
    axes[1].bar([x - width / 2 for x in x_pos], elap, width=width, color="#56B4E9", label="Elapsed")
    axes[1].bar(
        [x + width / 2 for x in x_pos], ev_t, width=width, color="#009E73", label="Evaluation"
    )
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(m_labels, rotation=22, ha="right", fontsize=8)
    axes[1].set_ylabel("Seconds per Unique Run (Seed Mean)")
    axes[1].set_title("Job Elapsed Time vs Test Evaluation Time")
    axes[1].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle(
        f"{synth_prefix}Phase 3 Final Evaluation — Deduplicated Timing (Across 3 Seed Means) "
        f"[{status_tag}]\n"
        f"{rev_tag}",
        fontsize=10.2,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))
    p6 = graphs_dir / "06_efficiency_and_mask_timing.png"
    fig.savefig(p6, dpi=300)
    plt.close(fig)
    generated.append(str(p6))

    # 7. Retained confusion breakdown
    fig, ax = plt.subplots(figsize=(9.8, 4.9))
    corr_rates, targ_rates, oth_rates = [], [], []
    for method in methods:
        m_rows = [r for r in rows if r["method"] == method]
        c_sum, t_sum, tot_sum = 0, 0, 0
        for r in m_rows:
            cm = r.get("confusion_matrix")
            cids = r.get("class_ids")
            if not isinstance(cm, list) or not isinstance(cids, list):
                continue
            n = len(cids)
            t_idx = cids.index(r["target"]) if r["target"] in cids else -1
            c_sum += sum(cm[i][i] for i in range(n))
            if t_idx >= 0:
                t_sum += sum(cm[i][t_idx] for i in range(n) if i != t_idx)
            tot_sum += sum(sum(cr) for cr in cm)
        corr_rates.append(c_sum / tot_sum if tot_sum else float("nan"))
        targ_rates.append(t_sum / tot_sum if tot_sum else float("nan"))
        rem = max(0.0, 1.0 - corr_rates[-1] - targ_rates[-1]) if tot_sum else float("nan")
        oth_rates.append(rem)

    ax.bar(x_pos, corr_rates, label="Correct Retained Identity", color="#009E73")
    ax.bar(
        x_pos,
        oth_rates,
        bottom=corr_rates,
        label="Other Retained Misclassification",
        color="#E69F00",
    )
    ax.bar(
        x_pos,
        targ_rates,
        bottom=[c + o for c, o in zip(corr_rates, oth_rates, strict=True)],
        label="Misclassified as Target Identity",
        color="#D55E00",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(m_labels)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Share of Retained Test Samples (R)")
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.95,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=8.5,
    )
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(
        f"{synth_prefix}Phase 3 Final Evaluation — Retained Confusion Breakdown [{status_tag}]\n"
        f"{sample_tag} | {rev_tag}",
        fontsize=9.8,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))
    p7 = graphs_dir / "07_retained_confusion_summary.png"
    fig.savefig(p7, dpi=300)
    plt.close(fig)
    generated.append(str(p7))

    return generated


def audit_public_export_privacy(export_dir: Path) -> list[str]:
    """Scan generated CSV/JSON text exports for forbidden private paths or identifiers."""
    violations: list[str] = []
    for path in sorted(Path(export_dir).rglob("*")):
        if not path.is_file() or path.suffix.lower() not in (".csv", ".json", ".md", ".txt"):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for token in PRIVATE_FORBIDDEN_SUBSTRINGS:
            if token in text:
                violations.append(f"Forbidden private token {token!r} found in {path.name}")
    return violations


def build_final_report(
    *,
    eval_root: Path,
    training_commit: str,
    eval_commit: str,
    out_dir: Path,
    expected_eval_campaign_id: str | None = None,
    expected_seeds: tuple[int, ...] = FINAL_SEEDS,
    expected_split_sha256: str | None = None,
    expected_config_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Rebuild all Phase 3 tables, diagnostics, confusion matrices, and plots from saved records."""
    audit = audit_final_evaluation(
        eval_root=eval_root,
        expected_training_commit=training_commit,
        expected_eval_commit=eval_commit,
        expected_eval_campaign_id=expected_eval_campaign_id,
        expected_seeds=expected_seeds,
        expected_split_sha256=expected_split_sha256,
        expected_config_hashes=expected_config_hashes,
    )

    base_out = Path(out_dir).resolve()
    tier_dir = base_out / audit["report_tier"]
    tier_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir = tier_dir / "graphs"

    per_target = _aggregate_per_target(audit["rows"])
    across_seeds = _aggregate_across_seeds(audit["rows"], audit["unique_runs"])
    pooled_summary = _aggregate_pooled_mia(audit["pooled_mia_rows"])

    # 1. results.csv (all 75 rows with full scalar metrics, paired diffs, diagnostics & counts)
    diag_fields = [
        "target_top1_rate",
        "target_score_mean",
        "target_score_median",
        "target_score_min",
        "target_score_max",
        "outcome_recognized",
        "outcome_unknown",
        "outcome_other",
        "outcome_retain_rejected",
        "forget_top1_counts_total",
        "probe_status",
        "probe_positive_class",
        "probe_iterations",
        "probe_forget_recall",
        "probe_retain_recall",
        "probe_tp",
        "probe_fp",
        "probe_tn",
        "probe_fn",
        "mia_threshold",
        "mia_direction",
        "mia_tie_rule",
        "mia_cohort",
        "mia_retained_diagnostic",
        "mia_tp",
        "mia_fp",
        "mia_tn",
        "mia_fn",
        "count_train_retain",
        "count_train_forget",
        "count_val_retain",
        "count_val_forget",
        "count_probe_retain",
        "count_probe_forget",
    ]
    results_fields = [
        "partition",
        "campaign_id",
        "eval_campaign_id",
        "training_commit",
        "eval_commit",
        "seed",
        "target",
        "method",
        "run_id",
        "n_retain",
        "n_forget",
        *SCALAR_METRICS,
        *REFERENCE_DIFF_METRICS,
        *diag_fields,
        *REQUIRED_TIMING_KEYS,
        "unavailable_reasons",
    ]
    results_rows = []
    for r in audit["rows"]:
        c = r.get("counts") or {}
        results_rows.append(
            {
                **r,
                "campaign_id": audit["campaign_id"],
                "eval_campaign_id": audit["eval_campaign_id"],
                "training_commit": audit["training_commit"],
                "eval_commit": audit["eval_commit"],
                "count_train_retain": (c.get("train") or {}).get("retain"),
                "count_train_forget": (c.get("train") or {}).get("forget"),
                "count_val_retain": (c.get("val") or {}).get("retain"),
                "count_val_forget": (c.get("val") or {}).get("forget"),
                "count_probe_retain": (c.get("probe") or {}).get("retain"),
                "count_probe_forget": (c.get("probe") or {}).get("forget"),
                "unavailable_reasons": ";".join(
                    f"{k}:{v}" for k, v in sorted((r.get("unavailable_reasons") or {}).items())
                ),
            }
        )
    results_csv = tier_dir / "results.csv"
    _write_csv(results_csv, results_fields, results_rows)

    # 2. per_target_summary.csv (25 target x method rows)
    per_target_fields = [
        "partition",
        "target",
        "method",
        "is_reference_method",
        "n_seeds",
        "n_retain",
        "n_forget",
        *[
            f"{m}_{s}"
            for m in (*SCALAR_METRICS, *REFERENCE_DIFF_METRICS, "target_top1_rate")
            for s in ("mean", "sd", "n_available")
        ],
        *[f"{t}_{s}" for t in REQUIRED_TIMING_KEYS for s in ("mean", "sd")],
    ]
    per_target_csv = tier_dir / "per_target_summary.csv"
    _write_csv(per_target_csv, per_target_fields, per_target)

    # 3. across_seeds_summary.csv (5 method rows)
    across_fields = [
        "partition",
        "method",
        "is_reference_method",
        "n_seeds",
        "n_target_seed_rows",
        "unique_runs",
        "n_retain_values",
        "n_forget_values",
        *[
            f"{m}_{s}"
            for m in (*SCALAR_METRICS, *REFERENCE_DIFF_METRICS, "target_top1_rate")
            for s in ("mean", "sd", "n_seeds_available", "n_rows_available")
        ],
        *[f"{t}_{s}" for t in REQUIRED_TIMING_KEYS for s in ("mean", "sd", "total")],
    ]
    across_csv = tier_dir / "across_seeds_summary.csv"
    _write_csv(across_csv, across_fields, across_seeds)

    # 4. reference_differences.csv
    ref_diff_fields = [
        "partition",
        "method",
        "is_reference_method",
        "n_seeds",
        "retained_agreement_mean",
        "retained_agreement_sd",
        "linear_cka_mean",
        "linear_cka_sd",
        *[f"{m}_{s}" for m in REFERENCE_DIFF_METRICS for s in ("mean", "sd")],
    ]
    ref_diff_csv = tier_dir / "reference_differences.csv"
    _write_csv(ref_diff_csv, ref_diff_fields, across_seeds)

    # 5. pooled_mia_per_seed.csv (15 rows) & pooled_mia_summary.csv (5 rows)
    pooled_per_seed_csv = tier_dir / "pooled_mia_per_seed.csv"
    _write_csv(
        pooled_per_seed_csv,
        [
            "seed",
            "method",
            "n_members",
            "n_nonmembers",
            "mia_roc_auc",
            "mia_balanced_accuracy",
            "mia_advantage",
            "tp",
            "fp",
            "tn",
            "fn",
            "dist_mia_roc_auc",
            "dist_mia_balanced_accuracy",
            "dist_mia_advantage",
            "unavailable_reasons",
        ],
        [
            {
                **pr,
                "unavailable_reasons": ";".join(
                    f"{k}:{v}" for k, v in sorted((pr.get("unavailable_reasons") or {}).items())
                ),
            }
            for pr in audit["pooled_mia_rows"]
        ],
    )

    pooled_csv = tier_dir / "pooled_mia_summary.csv"
    _write_csv(
        pooled_csv,
        [
            "partition",
            "method",
            "is_reference_method",
            "n_seeds",
            "n_members_per_seed",
            "n_nonmembers_per_seed",
            "pooled_mia_roc_auc_mean",
            "pooled_mia_roc_auc_sd",
            "pooled_mia_roc_auc_n_seeds_available",
            "pooled_mia_balanced_accuracy_mean",
            "pooled_mia_balanced_accuracy_sd",
            "pooled_mia_balanced_accuracy_n_seeds_available",
            "pooled_mia_advantage_mean",
            "pooled_mia_advantage_sd",
            "pooled_mia_advantage_n_seeds_available",
            "abs_diff_mia_roc_auc_vs_retrain_mean",
            "abs_diff_mia_roc_auc_vs_retrain_sd",
            "abs_diff_mia_balanced_accuracy_vs_retrain_mean",
            "abs_diff_mia_balanced_accuracy_vs_retrain_sd",
            "abs_diff_mia_advantage_vs_retrain_mean",
            "abs_diff_mia_advantage_vs_retrain_sd",
        ],
        pooled_summary,
    )

    # 6. timing_summary.csv (totals separately from seed-mean uncertainty)
    timing_rows: list[dict[str, Any]] = []
    for seed in audit["complete_seeds"]:
        u_runs = audit["seed_reports"][seed]["unique_runs"]
        timing_rows.append(
            {
                "scope": f"seed_{seed}",
                "unique_runs": len(u_runs),
                "total_compute_seconds": round(sum(r["compute_seconds"] for r in u_runs), 6),
                "total_mask_seconds": round(sum(r["mask_seconds"] for r in u_runs), 6),
                "total_elapsed_seconds": round(sum(r["elapsed_seconds"] for r in u_runs), 6),
                "total_evaluation_seconds": round(sum(r["evaluation_seconds"] for r in u_runs), 6),
            }
        )
    timing_rows.append({"scope": "campaign_total_valid_only", **audit["timing_totals"]})
    timing_csv = tier_dir / "timing_summary.csv"
    _write_csv(
        timing_csv,
        [
            "scope",
            "unique_runs",
            "total_compute_seconds",
            "total_mask_seconds",
            "total_elapsed_seconds",
            "total_evaluation_seconds",
        ],
        timing_rows,
    )

    # 7. Missingness, full diagnostics (histograms & forget top-1), confusion & per-ID accuracy
    missingness_csv = _export_missingness_summary(audit["rows"], audit["pooled_mia_rows"], tier_dir)
    target_hist_csv = _export_target_score_histograms(audit["rows"], tier_dir)
    forget_top1_csv = _export_forget_top1_confusion(audit["rows"], tier_dir)
    confusion_summary_csv, confusion_matrix_paths = _export_confusion_artifacts(
        audit["rows"], tier_dir
    )
    per_id_csv = _export_per_identity_accuracy(audit["rows"], tier_dir)

    # 8. Publication-quality graphs
    generated_graphs = _render_final_graphs(audit, across_seeds, pooled_summary, graphs_dir)

    # 9. Privacy scan over generated exports
    privacy_violations = audit_public_export_privacy(tier_dir)
    if privacy_violations:
        raise RuntimeError(
            "Privacy redaction gate failed on generated exports: " + "; ".join(privacy_violations)
        )

    all_generated = [
        results_csv,
        per_target_csv,
        across_csv,
        ref_diff_csv,
        pooled_per_seed_csv,
        pooled_csv,
        timing_csv,
        missingness_csv,
        target_hist_csv,
        forget_top1_csv,
        confusion_summary_csv,
        per_id_csv,
        *confusion_matrix_paths,
        *[Path(g) for g in generated_graphs],
    ]
    artifact_digests = {
        p.relative_to(tier_dir).as_posix(): sha256_file(p) for p in all_generated if p.is_file()
    }

    manifest_payload = {
        "schema_version": SCHEMA_VERSION,
        "partition": "test",
        "report_tier": audit["report_tier"],
        "is_complete": audit["is_complete"],
        "campaign_id": audit["campaign_id"],
        "eval_campaign_id": audit["eval_campaign_id"],
        "training_commit": audit["training_commit"],
        "eval_commit": audit["eval_commit"],
        "split_sha256": audit["split_sha256"],
        "config_hashes": audit["config_hashes"],
        "complete_seeds": audit["complete_seeds"],
        "excluded_seeds": audit["excluded_seeds"],
        "total_unique_runs": audit["total_unique_runs"],
        "expected_total_runs": audit["expected_total_runs"],
        "total_rows": audit["total_rows"],
        "expected_total_rows": audit["expected_total_rows"],
        "timing_totals": audit["timing_totals"],
        "issues": audit["issues"],
        "privacy_violations": privacy_violations,
        "artifact_sha256": artifact_digests,
    }
    report_manifest = tier_dir / "report_manifest.json"
    report_manifest.write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return {
        "out_dir": str(base_out),
        "output_dir": str(tier_dir),
        "report_tier": audit["report_tier"],
        "is_complete": audit["is_complete"],
        "report_manifest_json": str(report_manifest),
        "results_csv": str(results_csv),
        "per_target_summary_csv": str(per_target_csv),
        "across_seeds_summary_csv": str(across_csv),
        "reference_differences_csv": str(ref_diff_csv),
        "pooled_mia_per_seed_csv": str(pooled_per_seed_csv),
        "pooled_mia_summary_csv": str(pooled_csv),
        "timing_summary_csv": str(timing_csv),
        "missingness_summary_csv": str(missingness_csv),
        "target_score_histograms_csv": str(target_hist_csv),
        "forget_top1_confusion_csv": str(forget_top1_csv),
        "confusion_summary_csv": str(confusion_summary_csv),
        "per_identity_accuracy_csv": str(per_id_csv),
        "confusion_matrices": [str(p) for p in confusion_matrix_paths],
        "generated_graphs": generated_graphs,
        "summary": manifest_payload,
        "across_seeds_summary": across_seeds,
        "pooled_mia_summary": pooled_summary,
    }


def format_final_report_summary(report: dict[str, Any]) -> str:
    """Format a formal-English summary of Phase 3 final evaluation outputs."""
    summary = report["summary"]
    status = "COMPLETE" if summary["is_complete"] else "PARTIAL DIAGNOSTICS (INCOMPLETE)"
    lines = [
        "=" * 80,
        f"PHASE 3 FINAL EVALUATION REPORT — {status}",
        "Partition: HOLDOUT TEST ONLY (Probe used only for frozen-backbone linear probe fit)",
        f"Report tier: {summary['report_tier']} | Output dir: {report['output_dir']}",
        "=" * 80,
        f"Training campaign: {summary['campaign_id']} | "
        f"Eval campaign: {summary['eval_campaign_id']}",
        f"Training commit:   {summary['training_commit']}",
        f"Eval commit:       {summary['eval_commit']}",
        f"Complete seeds:    {summary['complete_seeds']} | Excluded: {summary['excluded_seeds']}",
        f"Valid runs/rows:   {summary['total_unique_runs']}/{summary['expected_total_runs']} "
        f"runs | {summary['total_rows']}/{summary['expected_total_rows']} rows",
    ]
    tt = summary["timing_totals"]
    lines.append(
        "Timing (unique run_id totals, valid seeds only): "
        f"compute={tt['total_compute_seconds']:.2f}s "
        f"(salun_mask={tt['total_mask_seconds']:.2f}s) | "
        f"elapsed={tt['total_elapsed_seconds']:.2f}s | "
        f"eval={tt['total_evaluation_seconds']:.2f}s"
    )
    if summary["issues"]:
        lines.append("\nAudit Flags / Integrity Issues:")
        for issue in summary["issues"]:
            lines.append(f"  - {issue}")
    return "\n".join(lines)
