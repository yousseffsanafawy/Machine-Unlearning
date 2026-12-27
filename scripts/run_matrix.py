"""Experiment 02 per-seed runner. Planning is read-only unless --execute is explicit."""

import argparse
import json
import re
from pathlib import Path

from forget_me.data.dataset import load_splits
from forget_me.matrix import plan, run_seed
from forget_me.unlearning.persistence import verify
from forget_me.utils.config import PATHS
from forget_me.utils.hashing import sha256_file

if __package__:
    from .tune_p25_s0 import TRUSTED, git_info, runtime
else:
    from tune_p25_s0 import TRUSTED, git_info, runtime


def preflight(identity: dict, expected: str) -> dict:
    git = git_info()
    if git["status"] or git["head"] != expected:
        raise RuntimeError("Execution requires a clean checkout at the expected revision")
    environment = runtime(identity["seed"], profile="colab-l4")
    if environment["gpu"] != "NVIDIA L4" or environment["capability"] != [8, 9]:
        raise RuntimeError("Experiment 02 requires an NVIDIA L4")
    if environment["cuda"] != "13.0" or environment["cudnn"] is None:
        raise RuntimeError("Incompatible CUDA or cuDNN runtime")
    if any(
        environment["versions"][name].partition("+")[2] != "cu130"
        for name in ("torch", "torchvision")
    ):
        raise RuntimeError("Expected the approved cu130 builds")
    split = PATHS.splits / "splits.json"
    names = PATHS.splits / "name_map.json"
    verify(split, identity["split_sha256"])
    verify(names, TRUSTED["name_map"])
    verify(
        PATHS.manifests / "images.csv",
        (PATHS.manifests / "images.csv.sha256").read_text().split()[0],
    )
    splits = load_splits(split)
    mapping = json.loads(names.read_bytes())
    expected_ids = {f"P{i:02d}": i for i in range(62)}
    if {row["public_id"]: row["class_index"] for row in splits["classes"]} != expected_ids or {
        key: row["class_index"] for key, row in mapping.items()
    } != expected_ids:
        raise ValueError("Incompatible label mapping")
    for row in splits["samples"]:
        if (
            row["partition"] in ("train", "val")
            and expected_ids[row["public_id"]] != row["class_index"]
        ):
            raise ValueError("Incompatible sample mapping")
    identity.update(
        environment=environment,
        name_map_sha256=TRUSTED["name_map"],
        manifest_input_sha256=sha256_file(PATHS.manifests / "images.csv"),
    )
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--persist-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.expected_commit):
        parser.error("--expected-commit must be a full lowercase Git SHA")
    identity = plan(args.seed)
    identity["commit_sha"] = args.expected_commit
    if not args.execute:
        print(
            json.dumps(
                {
                    **identity,
                    "status": "plan",
                    "job_count": len(identity["jobs"]),
                    "resume": args.resume,
                    "baseline_audit": "pending execution preflight",
                }
            )
        )
        return
    splits = preflight(identity, args.expected_commit)
    manifest = run_seed(
        identity,
        splits,
        args.out,
        args.persist_root,
        baseline_root=args.baseline_root,
        resume=args.resume,
    )
    print(
        json.dumps(
            {"status": manifest["status"], "seed": args.seed, "job_count": len(manifest["runs"])}
        )
    )


if __name__ == "__main__":
    main()
