"""Pyxis CLI entry point."""

from __future__ import annotations

import argparse
import sys

from pyxis.adapters.consistency import (
    DEFAULT_CONSISTENCY_POLICIES,
    DEFAULT_MIN_SPEARMAN,
    run_consistency_validation,
)
from pyxis.adapters.datasets import prepare_dataset
from pyxis.adapters.evaluation import POLICY_CHOICES, evaluate_dataset
from pyxis.adapters.experiment import run_dual_mode_experiment
from pyxis.adapters.packaging import package_experiment_records
from pyxis.core.data import DataError
from pyxis.env import REWARD_MODES
from pyxis.policies.checkpoint import load_checkpoint
from pyxis.train.config import DEFAULT_TRAIN_SETTINGS, TrainConfig
from pyxis.train.runner import run_training

_TRAIN_OPTION_FIELDS = (
    "manifest",
    "prepared",
    "output",
    "reward_mode",
    "split",
    "seed",
    "max_steps",
    "preview_size",
    "step_cost",
    "gamma",
    "gae_lambda",
    "learning_rate",
    "clip_coef",
    "ent_coef",
    "vf_coef",
    "max_grad_norm",
    "update_epochs",
    "num_minibatches",
    "pages_per_iteration",
    "iterations",
    "hidden_dim",
)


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

    train = subparsers.add_parser(
        "train", help="Run the CleanRL-style PPO training loop"
    )
    train.add_argument("--manifest", default=None, help="Data manifest JSON")
    train.add_argument("--prepared", default=None, help="Prepared splits directory")
    train.add_argument("--output", default=None, help="Output directory (outside git)")
    train.add_argument(
        "--reward-mode",
        dest="reward_mode",
        choices=REWARD_MODES,
        default=None,
        help="Terminal reward mode",
    )
    train.add_argument("--split", default=None, help="Data split (train/val/test)")
    train.add_argument("--seed", type=int, default=None, help="Random seed")
    train.add_argument("--max-steps", dest="max_steps", type=int, default=None)
    train.add_argument("--preview-size", dest="preview_size", type=int, default=None)
    train.add_argument("--step-cost", dest="step_cost", type=float, default=None)
    train.add_argument("--gamma", type=float, default=None)
    train.add_argument("--gae-lambda", dest="gae_lambda", type=float, default=None)
    train.add_argument(
        "--learning-rate", dest="learning_rate", type=float, default=None
    )
    train.add_argument("--clip-coef", dest="clip_coef", type=float, default=None)
    train.add_argument("--ent-coef", dest="ent_coef", type=float, default=None)
    train.add_argument("--vf-coef", dest="vf_coef", type=float, default=None)
    train.add_argument(
        "--max-grad-norm", dest="max_grad_norm", type=float, default=None
    )
    train.add_argument(
        "--update-epochs", dest="update_epochs", type=int, default=None
    )
    train.add_argument(
        "--num-minibatches", dest="num_minibatches", type=int, default=None
    )
    train.add_argument(
        "--pages-per-iteration", dest="pages_per_iteration", type=int, default=None
    )
    train.add_argument("--iterations", type=int, default=None)
    train.add_argument("--hidden-dim", dest="hidden_dim", type=int, default=None)
    train.add_argument(
        "--resume", default=None, help="Checkpoint to resume training from"
    )
    train.add_argument(
        "--smoke",
        action="store_true",
        help="Mark the run as an end-to-end smoke run in the report",
    )

    consistency = subparsers.add_parser(
        "consistency",
        help="Validate unpaired proxy vs paired ground-truth ranking on frozen pages",
    )
    consistency.add_argument("--manifest", required=True, help="Data manifest JSON")
    consistency.add_argument(
        "--prepared", required=True, help="Output directory from `pyxis prepare`"
    )
    consistency.add_argument(
        "--split",
        default="test",
        choices=("train", "val", "test"),
        help="Frozen paired split to validate",
    )
    consistency.add_argument(
        "--policies",
        default=",".join(DEFAULT_CONSISTENCY_POLICIES),
        help="Comma-separated baseline policies to include as candidates",
    )
    consistency.add_argument(
        "--checkpoint",
        action="append",
        default=None,
        help="Checkpoint to include as a candidate (repeatable)",
    )
    consistency.add_argument(
        "--max-steps", dest="max_steps", type=int, default=5
    )
    consistency.add_argument(
        "--preview-size", dest="preview_size", type=int, default=64
    )
    consistency.add_argument("--seed", type=int, default=0)
    consistency.add_argument(
        "--min-spearman",
        dest="min_spearman",
        type=float,
        default=DEFAULT_MIN_SPEARMAN,
        help="Minimum overall Spearman correlation for a consistent verdict",
    )
    consistency.add_argument(
        "--output", required=True, help="Output directory for JSON/Markdown reports (outside git)"
    )

    experiment = subparsers.add_parser(
        "experiment",
        help="Run paired and unpaired training/evaluation and close both reports",
    )
    experiment.add_argument("--paired-manifest", dest="paired_manifest", required=True)
    experiment.add_argument("--paired-prepared", dest="paired_prepared", required=True)
    experiment.add_argument(
        "--unpaired-manifest", dest="unpaired_manifest", required=True
    )
    experiment.add_argument(
        "--unpaired-prepared", dest="unpaired_prepared", required=True
    )
    experiment.add_argument(
        "--consistency-manifest", dest="consistency_manifest", required=True
    )
    experiment.add_argument(
        "--consistency-prepared", dest="consistency_prepared", required=True
    )
    experiment.add_argument("--output", required=True)
    experiment.add_argument("--seed", type=int, default=0)
    experiment.add_argument("--iterations", type=int, default=1)
    experiment.add_argument("--max-steps", dest="max_steps", type=int, default=5)
    experiment.add_argument(
        "--preview-size", dest="preview_size", type=int, default=64
    )
    experiment.add_argument("--hidden-dim", dest="hidden_dim", type=int, default=64)
    experiment.add_argument(
        "--pages-per-iteration", dest="pages_per_iteration", type=int, default=1
    )
    experiment.add_argument(
        "--update-epochs", dest="update_epochs", type=int, default=1
    )
    experiment.add_argument(
        "--step-cost", dest="step_cost", type=float, default=0.0
    )
    experiment.add_argument("--eval-split", dest="eval_split", default="val")
    experiment.add_argument(
        "--consistency-split", dest="consistency_split", default="test"
    )
    experiment.add_argument(
        "--policies",
        default=",".join(DEFAULT_CONSISTENCY_POLICIES),
        help="Comma-separated baseline policies for consistency candidates",
    )
    experiment.add_argument(
        "--min-spearman",
        dest="min_spearman",
        type=float,
        default=DEFAULT_MIN_SPEARMAN,
    )
    experiment.add_argument(
        "--smoke",
        action="store_true",
        help="Mark the run as an end-to-end smoke run in the reports",
    )

    package = subparsers.add_parser(
        "package",
        help="Bundle experiment records into a GitHub Release tar.gz asset",
    )
    package.add_argument(
        "--runs", nargs="+", required=True, help="Run/experiment output directories"
    )
    package.add_argument(
        "--output", required=True, help="Output .tar.gz archive (outside git)"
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


def _run_train(args) -> int:
    try:
        base: dict = {}
        if args.resume:
            loaded = load_checkpoint(args.resume)
            base = dict(loaded.metadata.get("config") or {})
        overrides = {
            name: getattr(args, name)
            for name in _TRAIN_OPTION_FIELDS
            if getattr(args, name) is not None
        }
        if args.smoke:
            overrides["smoke"] = True
        merged = {**DEFAULT_TRAIN_SETTINGS, **base, **overrides}
        config = TrainConfig.from_dict(merged)
        run_training(config, resume_checkpoint=args.resume)
    except (DataError, ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"pyxis train: {exc}", file=sys.stderr)
        return 2
    return 0


def _run_consistency(args) -> int:
    try:
        run_consistency_validation(
            manifest=args.manifest,
            prepared=args.prepared,
            split=args.split,
            policies=args.policies,
            checkpoints=args.checkpoint,
            max_steps=args.max_steps,
            preview_size=args.preview_size,
            seed=args.seed,
            min_spearman=args.min_spearman,
            output=args.output,
        )
    except (DataError, ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"pyxis consistency: {exc}", file=sys.stderr)
        return 2
    return 0


def _run_experiment(args) -> int:
    try:
        run_dual_mode_experiment(
            paired_manifest=args.paired_manifest,
            paired_prepared=args.paired_prepared,
            unpaired_manifest=args.unpaired_manifest,
            unpaired_prepared=args.unpaired_prepared,
            consistency_manifest=args.consistency_manifest,
            consistency_prepared=args.consistency_prepared,
            output=args.output,
            seed=args.seed,
            iterations=args.iterations,
            max_steps=args.max_steps,
            preview_size=args.preview_size,
            hidden_dim=args.hidden_dim,
            pages_per_iteration=args.pages_per_iteration,
            update_epochs=args.update_epochs,
            step_cost=args.step_cost,
            eval_split=args.eval_split,
            consistency_split=args.consistency_split,
            policies=args.policies,
            min_spearman=args.min_spearman,
            smoke=args.smoke,
        )
    except (DataError, ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"pyxis experiment: {exc}", file=sys.stderr)
        return 2
    return 0


def _run_package(args) -> int:
    try:
        package_experiment_records(args.runs, args.output)
    except (DataError, ValueError, OSError) as exc:
        print(f"pyxis package: {exc}", file=sys.stderr)
        return 2
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "prepare":
        return _run_prepare(args)
    if args.command == "evaluate":
        return _run_evaluate(args)
    if args.command == "train":
        return _run_train(args)
    if args.command == "consistency":
        return _run_consistency(args)
    if args.command == "experiment":
        return _run_experiment(args)
    if args.command == "package":
        return _run_package(args)
    parser.error(f"unknown command {args.command!r}")
    return 2
