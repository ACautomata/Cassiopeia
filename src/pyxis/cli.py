"""Minimal Pyxis CLI entry point (commands arrive in later tickets)."""

from __future__ import annotations

import argparse
import sys

from pyxis.adapters.datasets import prepare_dataset
from pyxis.adapters.evaluation import POLICY_CHOICES, evaluate_dataset
from pyxis.core.data import DataError
from pyxis.env import REWARD_MODES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyxis",
        description="Pyxis: sequential page-restoration agent.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser(
        "prepare", help="Validate a data manifest and write deterministic splits"
    )
    prepare.add_argument("--manifest", required=True, help="Data manifest JSON")
    prepare.add_argument("--output", required=True, help="Output directory (outside git)")

    evaluate = subparsers.add_parser(
        "evaluate",
        help="Evaluate a baseline or checkpoint policy in inference mode",
    )
    evaluate.add_argument("--manifest", required=True, help="Data manifest JSON")
    evaluate.add_argument(
        "--prepared", required=True, help="Output directory from `pyxis prepare`"
    )
    evaluate.add_argument(
        "--split", default="test", choices=("train", "val", "test"), help="Split to evaluate"
    )
    evaluate.add_argument(
        "--policy",
        default="fixed_order",
        choices=POLICY_CHOICES,
        help="Policy to evaluate (checkpoint loads --checkpoint)",
    )
    evaluate.add_argument("--checkpoint", default=None, help="Policy checkpoint path")
    evaluate.add_argument(
        "--reward-mode",
        default="unpaired",
        choices=REWARD_MODES,
        help="Terminal reward mode",
    )
    evaluate.add_argument("--max-steps", type=int, default=5, help="Maximum rollout steps")
    evaluate.add_argument(
        "--step-cost", type=float, default=0.0, help="Cost charged per action"
    )
    evaluate.add_argument("--seed", type=int, default=0, help="Random seed")
    evaluate.add_argument(
        "--preview-size", type=int, default=64, help="Policy observation preview size"
    )
    evaluate.add_argument(
        "--output", required=True, help="Output directory for JSON/Markdown reports (outside git)"
    )
    return parser


def _run_prepare(args) -> int:
    try:
        prepare_dataset(args.manifest, args.output)
    except DataError as exc:
        print(f"pyxis prepare: {exc}", file=sys.stderr)
        return 2
    return 0


def _run_evaluate(args) -> int:
    try:
        evaluate_dataset(
            manifest=args.manifest,
            prepared=args.prepared,
            split=args.split,
            policy=args.policy,
            checkpoint=args.checkpoint,
            reward_mode=args.reward_mode,
            max_steps=args.max_steps,
            step_cost=args.step_cost,
            seed=args.seed,
            preview_size=args.preview_size,
            output=args.output,
        )
    except (DataError, ValueError) as exc:
        print(f"pyxis evaluate: {exc}", file=sys.stderr)
        return 2
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "prepare":
        return _run_prepare(args)
    if args.command == "evaluate":
        return _run_evaluate(args)
    parser.error(f"unknown command {args.command!r}")
    return 2
