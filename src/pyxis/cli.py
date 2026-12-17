"""Pyxis CLI entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pyxis.adapters.consistency import (
    DEFAULT_CONSISTENCY_POLICIES,
    DEFAULT_MIN_SPEARMAN,
    ConsistencyValidator,
)
from pyxis.adapters.datasets import DatasetPreparer, GitOutputGuard
from pyxis.adapters.evaluation import POLICY_CHOICES, DatasetEvaluator
from pyxis.adapters.experiment import DualModeExperimentRunner
from pyxis.adapters.packaging import ReleaseArchivePackager
from pyxis.adapters.sources import RealSourceCatalog
from pyxis.adapters.storage import AtomicFileWriter
from pyxis.adapters.synthetic import SyntheticDatasetWriter
from pyxis.core.data import DataError
from pyxis.env import REWARD_MODES
from pyxis.policies.checkpoint import PolicyCheckpointStore
from pyxis.train.config import (
    DEFAULT_TRAIN_SETTINGS,
    TRAIN_POLICY_TYPES,
    TrainConfig,
)
from pyxis.train.runner import TrainingRunner

_TRAIN_OPTION_FIELDS = (
    "manifest",
    "prepared",
    "output",
    "reward_mode",
    "split",
    "policy_type",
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
    "validation_interval",
    "iterations",
    "hidden_dim",
)


class PyxisArgumentParser:
    """Build the argparse parser for the Pyxis CLI."""

    def build(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            prog="pyxis",
            description="Pyxis: sequential page-restoration agent.",
        )
        subparsers = parser.add_subparsers(dest="command", required=True)

        prepare = subparsers.add_parser(
            "prepare", help="Validate a data manifest and write deterministic splits"
        )
        prepare.add_argument("--manifest", required=True, help="Data manifest JSON")
        prepare.add_argument(
            "--output", required=True, help="Output directory (outside git)"
        )

        evaluate = subparsers.add_parser(
            "evaluate",
            help="Evaluate a baseline or checkpoint policy in inference mode",
        )
        evaluate.add_argument("--manifest", required=True, help="Data manifest JSON")
        evaluate.add_argument(
            "--prepared", required=True, help="Output directory from `pyxis prepare`"
        )
        evaluate.add_argument(
            "--split",
            default="test",
            choices=("train", "val", "test"),
            help="Split to evaluate",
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
        evaluate.add_argument(
            "--max-steps", type=int, default=5, help="Maximum rollout steps"
        )
        evaluate.add_argument(
            "--step-cost", type=float, default=0.0, help="Cost charged per action"
        )
        evaluate.add_argument("--seed", type=int, default=0, help="Random seed")
        evaluate.add_argument(
            "--preview-size", type=int, default=64, help="Policy observation preview size"
        )
        evaluate.add_argument(
            "--allow-research-eval",
            action="store_true",
            help="Opt in to local evaluation of research_eval entries (never training)",
        )
        evaluate.add_argument(
            "--output",
            required=True,
            help="Output directory for JSON/Markdown reports (outside git)",
        )

        train = subparsers.add_parser(
            "train", help="Run PPO or baseline training"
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
        train.add_argument(
        "--split", default=None, choices=("train", "val"), help="Training data split"
    )
        train.add_argument(
            "--policy",
            dest="policy_type",
            choices=TRAIN_POLICY_TYPES,
            default=None,
            help="Policy type: ppo or a baseline (fixed_order/random/greedy)",
        )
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
        train.add_argument(
            "--validation-interval", dest="validation_interval", type=int, default=None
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
        consistency.add_argument("--max-steps", dest="max_steps", type=int, default=5)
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
            "--allow-research-eval",
            action="store_true",
            help="Opt in to local consistency validation of research_eval entries",
        )
        consistency.add_argument(
            "--output",
            required=True,
            help="Output directory for JSON/Markdown reports (outside git)",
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

        sources = subparsers.add_parser(
            "sources",
            help="Print or write the real data source catalog and frozen candidates",
        )
        sources.add_argument(
            "--output", default=None, help="Optional JSON output path (outside git)"
        )

        synthetic = subparsers.add_parser(
            "synthetic",
            help="Generate a synthetic degradation dataset and unified manifest",
        )
        synthetic.add_argument("--output", required=True, help="Output dataset directory")
        synthetic.add_argument("--count", type=int, default=1)
        synthetic.add_argument("--seed", type=int, default=0)
        synthetic.add_argument("--content", default="text")
        synthetic.add_argument("--geometry", default="none")
        synthetic.add_argument(
            "--photometric",
            default="none",
            help="Comma-separated degradation names or a JSON list of op specs",
        )
        synthetic.add_argument("--scenario", default="normal")
        synthetic.add_argument("--width", type=int, default=480)
        synthetic.add_argument("--height", type=int, default=640)
        synthetic.add_argument("--split", default="train", choices=("train", "val"))
        synthetic.add_argument("--group-prefix", dest="group_prefix", default="synthetic")
        return parser


class CommandDispatcher:
    """Dispatch parsed CLI arguments to the matching use case."""

    def __init__(self):
        self.preparer = DatasetPreparer()
        self.evaluator = DatasetEvaluator()
        self.trainer = TrainingRunner()
        self.validator = ConsistencyValidator()
        self.experimenter = DualModeExperimentRunner()
        self.packager = ReleaseArchivePackager()
        self.catalog = RealSourceCatalog()
        self.writer = AtomicFileWriter()
        self.checkpoint_store = PolicyCheckpointStore()
        self.synthetic_writer = SyntheticDatasetWriter()
        self.output_guard = GitOutputGuard()

    def run_prepare(self, args) -> int:
        try:
            self.preparer.prepare(args.manifest, args.output)
            print(f"Prepared splits: {Path(args.output) / 'splits.json'}")
        except DataError as exc:
            print(f"pyxis prepare: {exc}", file=sys.stderr)
            return 2
        return 0

    def run_evaluate(self, args) -> int:
        try:
            self.evaluator.evaluate(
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
                allow_research_eval=args.allow_research_eval,
            )
            print(f"Evaluation report: {Path(args.output) / 'report.json'}")
        except (DataError, ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"pyxis evaluate: {exc}", file=sys.stderr)
            return 2
        return 0

    def run_train(self, args) -> int:
        try:
            base: dict = {}
            if args.resume:
                loaded = self.checkpoint_store.load(args.resume)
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
            self.trainer.run(config, resume_checkpoint=args.resume)
            print(f"Training report: {Path(config.output) / 'report.json'}")
        except (DataError, ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"pyxis train: {exc}", file=sys.stderr)
            return 2
        return 0

    def run_consistency(self, args) -> int:
        try:
            self.validator.run(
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
                allow_research_eval=args.allow_research_eval,
            )
            print(f"Consistency report: {Path(args.output) / 'report.json'}")
        except (DataError, ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"pyxis consistency: {exc}", file=sys.stderr)
            return 2
        return 0

    def run_experiment(self, args) -> int:
        try:
            self.experimenter.run(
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

    def run_package(self, args) -> int:
        try:
            self.packager.package(args.runs, args.output)
        except (DataError, ValueError, OSError) as exc:
            print(f"pyxis package: {exc}", file=sys.stderr)
            return 2
        return 0

    def run_sources(self, args) -> int:
        try:
            payload = self.catalog.as_dict()
            if args.output:
                self.output_guard.ensure_outside_git(Path(args.output).parent)
                self.writer.write_json(args.output, payload)
                print(f"Source catalog: {args.output}")
            else:
                print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
        except (DataError, ValueError, OSError) as exc:
            print(f"pyxis sources: {exc}", file=sys.stderr)
            return 2
        return 0

    def parse_photometric(self, value):
        text = str(value).strip()
        if text.startswith("["):
            return json.loads(text)
        return text

    def run_synthetic(self, args) -> int:
        try:
            self.synthetic_writer.write(
                args.output,
                count=args.count,
                seed=args.seed,
                content=args.content,
                geometry=args.geometry,
                photometric=self.parse_photometric(args.photometric),
                width=args.width,
                height=args.height,
                split=args.split,
                group_prefix=args.group_prefix,
                scenario=args.scenario,
            )
            print(f"Synthetic manifest: {Path(args.output) / 'manifest.json'}")
        except (DataError, ValueError, OSError) as exc:
            print(f"pyxis synthetic: {exc}", file=sys.stderr)
            return 2
        return 0

    def dispatch(self, args) -> int:
        handlers = {
            "prepare": self.run_prepare,
            "evaluate": self.run_evaluate,
            "train": self.run_train,
            "consistency": self.run_consistency,
            "experiment": self.run_experiment,
            "package": self.run_package,
            "sources": self.run_sources,
            "synthetic": self.run_synthetic,
        }
        handler = handlers.get(args.command)
        if handler is None:
            raise ValueError(f"unknown command {args.command!r}")
        return handler(args)


def main(argv=None) -> int:
    parser = PyxisArgumentParser().build()
    args = parser.parse_args(argv)
    return CommandDispatcher().dispatch(args)
