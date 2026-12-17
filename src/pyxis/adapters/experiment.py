"""Outer adapter: run paired and unpaired experiments and close their reports.

Each reward mode gets its own reproducible training config, metrics, PPO
checkpoint, inference evaluation report and checkpoint reference. A frozen
paired consistency report ties the unpaired proxy metric back to paired
ground-truth quality.
"""

from __future__ import annotations

import json
from pathlib import Path

from pyxis.adapters.consistency import (
    DEFAULT_CONSISTENCY_POLICIES,
    DEFAULT_MIN_SPEARMAN,
    ConsistencyValidator,
)
from pyxis.adapters.datasets import GitOutputGuard
from pyxis.adapters.evaluation import DatasetEvaluator
from pyxis.adapters.storage import AtomicFileWriter, FileChecksum
from pyxis.core.data import DataError, Split
from pyxis.train.config import TrainConfig
from pyxis.train.runner import (
    SMOKE_DISCLAIMER,
    TRAIN_DISCLAIMER,
    TrainingRunner,
)

PROXY_DISCLAIMER = (
    "Unpaired reward and unpaired quality gain are proxy metrics estimated "
    "without a clean reference; they are not true restoration quality. The "
    "consistency report measures rank agreement with paired ground-truth "
    "quality on frozen paired pages."
)
ISOLATION_NOTE = (
    "Experiment logs, checkpoints and samples are written outside git. Large "
    "checkpoints and samples stay on persistent storage; use `pyxis package` "
    "to create a GitHub Release asset from the experiment records."
)


class CheckpointReferenceBuilder:
    """Describe a checkpoint file for experiment reports."""

    def format(self, path) -> str | None:
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if isinstance(payload, dict):
            return payload.get("format")
        return None

    def reference(self, path) -> dict:
        checkpoint = Path(path)
        return {
            "path": str(checkpoint),
            "format": self.format(checkpoint),
            "sha256": FileChecksum.sha256(checkpoint),
            "size_bytes": int(checkpoint.stat().st_size),
        }


class DualModeReportMarkdownRenderer:
    """Render the dual-mode experiment report as Markdown."""

    def render(self, report: dict) -> str:
        lines = [
            "# Pyxis dual-mode experiment report",
            "",
            f"> {report['disclaimer']}",
            "",
            "## Configuration",
            "",
            f"- seed: `{report['config']['seed']}`",
            f"- iterations: `{report['config']['iterations']}`",
            f"- max steps: `{report['config']['max_steps']}`",
            f"- preview size: `{report['config']['preview_size']}`",
            f"- hidden dim: `{report['config']['hidden_dim']}`",
            f"- step cost: `{report['config']['step_cost']}`",
            f"- eval split: `{report['config']['eval_split']}`",
            f"- consistency split: `{report['config']['consistency_split']}`",
            "",
        ]
        for mode in ("paired", "unpaired"):
            entry = report["modes"][mode]
            reference = entry["checkpoint_reference"]
            lines.extend(
                [
                    f"## Reward mode: {mode}",
                    "",
                    f"- reward mode role: `{entry['reward_mode_role']}`",
                    f"- config: `{entry['config_path']}`",
                    f"- metrics: `{entry['metrics_path']}`",
                    f"- training report: `{entry['train_report_path']}`",
                    f"- evaluation report: `{entry['evaluation_report_path']}`",
                    f"- checkpoint latest: `{entry['checkpoint']['latest']}`",
                    f"- checkpoint best: `{entry['checkpoint']['best']}`",
                    f"- checkpoint reference: `{reference['path']}` "
                    f"(format `{reference['format']}`, sha256 `{reference['sha256']}`)",
                    "",
                ]
            )
        consistency = report["consistency"]
        lines.extend(
            [
                "## Paired / unpaired consistency",
                "",
                f"- report: `{consistency['report_json']}`",
                f"- markdown: `{consistency['report_md']}`",
                f"- verdict: `{consistency['verdict']}`",
                f"- paired metric role: `{consistency['paired_metric_role']}`",
                f"- unpaired metric role: `{consistency['unpaired_metric_role']}`",
                f"- spearman rank correlation: `{consistency['spearman_rank_correlation']}`",
            ]
        )
        if consistency.get("warning"):
            lines.append(f"- warning: {consistency['warning']}")
        lines.extend(["", "## Notes", ""])
        for note in report["notes"]:
            lines.append(f"- {note}")
        lines.append("")
        return "\n".join(lines)


class DualModeExperimentRunner:
    """Run paired and unpaired training/evaluation plus consistency validation."""

    def __init__(self):
        self.output_guard = GitOutputGuard()
        self.trainer = TrainingRunner()
        self.evaluator = DatasetEvaluator()
        self.validator = ConsistencyValidator()
        self.checkpoint_references = CheckpointReferenceBuilder()
        self.markdown = DualModeReportMarkdownRenderer()
        self.writer = AtomicFileWriter()

    def run(
        self,
        *,
        paired_manifest,
        paired_prepared,
        unpaired_manifest,
        unpaired_prepared,
        consistency_manifest,
        consistency_prepared,
        output,
        seed: int = 0,
        iterations: int = 1,
        max_steps: int = 5,
        preview_size: int = 64,
        hidden_dim: int = 64,
        pages_per_iteration: int = 1,
        update_epochs: int = 1,
        step_cost: float = 0.0,
        eval_split: str = "val",
        consistency_split: str = "test",
        policies=DEFAULT_CONSISTENCY_POLICIES,
        min_spearman: float = DEFAULT_MIN_SPEARMAN,
        smoke: bool = False,
    ) -> dict:
        try:
            evaluation_split = Split(eval_split)
            frozen_split = Split(consistency_split)
        except ValueError as exc:
            raise DataError(str(exc)) from exc
        if isinstance(policies, str):
            policy_names = tuple(
                item.strip() for item in policies.split(",") if item.strip()
            )
        else:
            policy_names = tuple(policies)
        output_path = Path(output)
        self.output_guard.ensure_outside_git(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        datasets = {
            "paired": (paired_manifest, paired_prepared),
            "unpaired": (unpaired_manifest, unpaired_prepared),
        }
        modes: dict[str, dict] = {}
        checkpoints_for_consistency: list[tuple[str, str]] = []
        for mode in ("paired", "unpaired"):
            manifest, prepared = datasets[mode]
            mode_output = output_path / mode
            train_output = mode_output / "train"
            eval_output = mode_output / "evaluate"
            config = TrainConfig(
                manifest=str(manifest),
                prepared=str(prepared),
                output=str(train_output),
                reward_mode=mode,
                split="train",
                seed=int(seed),
                max_steps=int(max_steps),
                preview_size=int(preview_size),
                step_cost=float(step_cost),
                update_epochs=int(update_epochs),
                pages_per_iteration=int(pages_per_iteration),
                iterations=int(iterations),
                hidden_dim=int(hidden_dim),
                smoke=bool(smoke),
            )
            train_report = self.trainer.run(config)
            self.evaluator.evaluate(
                manifest=manifest,
                prepared=prepared,
                split=evaluation_split.value,
                policy="checkpoint",
                checkpoint=train_output / "checkpoint_latest.pt",
                reward_mode=mode,
                max_steps=int(max_steps),
                step_cost=float(step_cost),
                seed=int(seed),
                preview_size=int(preview_size),
                output=eval_output,
            )
            latest = Path(train_report["checkpoint"]["latest"])
            best = Path(train_report["checkpoint"]["best"])
            checkpoints_for_consistency.append((mode, str(latest)))
            modes[mode] = {
                "reward_mode": mode,
                "reward_mode_role": "ground_truth" if mode == "paired" else "proxy",
                "config_path": str(train_output / "config.json"),
                "metrics_path": str(train_output / "metrics.jsonl"),
                "trajectories_path": str(train_output / "trajectories.jsonl"),
                "train_report_path": str(train_output / "report.json"),
                "train_report_markdown_path": str(train_output / "report.md"),
                "evaluation_report_path": str(eval_output / "report.json"),
                "evaluation_markdown_path": str(eval_output / "report.md"),
                "checkpoint": {
                    "latest": str(latest),
                    "best": str(best),
                    "best_reward": train_report["checkpoint"]["best_reward"],
                },
                "checkpoint_reference": self.checkpoint_references.reference(latest),
                "reproducible_config": config.to_dict(),
            }

        consistency_output = output_path / "consistency"
        consistency_report = self.validator.run(
            manifest=consistency_manifest,
            prepared=consistency_prepared,
            split=frozen_split.value,
            policies=policy_names,
            checkpoints=checkpoints_for_consistency,
            max_steps=int(max_steps),
            preview_size=int(preview_size),
            seed=int(seed),
            min_spearman=float(min_spearman),
            output=consistency_output,
        )
        consistency_summary = consistency_report["summary"]

        disclaimer = (SMOKE_DISCLAIMER if smoke else TRAIN_DISCLAIMER) + " " + PROXY_DISCLAIMER
        report = {
            "version": 1,
            "smoke_run": bool(smoke),
            "disclaimer": disclaimer,
            "config": {
                "paired_manifest": str(paired_manifest),
                "paired_prepared": str(paired_prepared),
                "unpaired_manifest": str(unpaired_manifest),
                "unpaired_prepared": str(unpaired_prepared),
                "consistency_manifest": str(consistency_manifest),
                "consistency_prepared": str(consistency_prepared),
                "seed": int(seed),
                "iterations": int(iterations),
                "max_steps": int(max_steps),
                "preview_size": int(preview_size),
                "hidden_dim": int(hidden_dim),
                "pages_per_iteration": int(pages_per_iteration),
                "update_epochs": int(update_epochs),
                "step_cost": float(step_cost),
                "eval_split": eval_split,
                "consistency_split": consistency_split,
                "policies": list(policy_names),
                "min_spearman": float(min_spearman),
            },
            "modes": modes,
            "consistency": {
                "report_json": str(consistency_output / "report.json"),
                "report_md": str(consistency_output / "report.md"),
                "verdict": consistency_summary["verdict"],
                "paired_metric_role": consistency_summary["paired_metric_role"],
                "unpaired_metric_role": consistency_summary["unpaired_metric_role"],
                "spearman_rank_correlation": consistency_summary[
                    "spearman_rank_correlation"
                ],
                "warning": consistency_summary.get("warning"),
                "summary": consistency_summary,
            },
            "artifact_isolation": {
                "output_outside_git": True,
                "note": ISOLATION_NOTE,
            },
            "notes": [
                PROXY_DISCLAIMER,
                ISOLATION_NOTE,
                "Smoke runs verify the end-to-end interface and do not claim "
                "convergence or superiority over baselines or the existing "
                "Cassiopeia pipeline.",
            ],
        }
        self.writer.write_json(output_path / "experiment.json", report)
        self.writer.write_text(
            output_path / "experiment.md", self.markdown.render(report)
        )
        return report
