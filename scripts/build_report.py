"""Rebuild Phase 3 final evaluation CSVs, confusion matrices, and plots from saved records.

Shared Interface v1 CLI:
    python scripts/build_report.py \
        --eval-root PRIVATE_EVAL_ROOT \
        --training-commit TRAIN_SHA \
        --eval-commit EVAL_SHA \
        --out REPORT_ROOT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from forget_me.final_reports import (
    build_final_report,
    format_final_report_summary,
    validate_eval_campaign_id,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild Phase 3 final evaluation tables, confusion matrices, and plots "
            "strictly from saved evaluation artifacts (zero inference)."
        )
    )
    parser.add_argument(
        "--eval-root",
        type=Path,
        required=True,
        help="Private campaign evaluation root containing seed_0, seed_1, seed_2.",
    )
    parser.add_argument(
        "--training-commit",
        type=str,
        required=True,
        help="Immutable 40-char training Git commit SHA (e99e993...).",
    )
    parser.add_argument(
        "--eval-commit",
        type=str,
        required=True,
        help="Frozen 40-char evaluator Git commit SHA (eval-frozen).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output root for complete/ or partial_diagnostics/ reports.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    eval_campaign_id = validate_eval_campaign_id(args.eval_root.resolve().name)
    report = build_final_report(
        eval_root=args.eval_root,
        training_commit=args.training_commit,
        eval_commit=args.eval_commit,
        expected_eval_campaign_id=eval_campaign_id,
        out_dir=args.out,
    )
    print(format_final_report_summary(report))
    return 0 if report["is_complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
