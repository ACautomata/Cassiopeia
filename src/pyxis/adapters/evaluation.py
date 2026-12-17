"""Outer evaluation adapter: run policies in inference mode and build reports."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from pyxis.adapters.checkpoint_registry import (
    CHECKPOINT_FORMAT_V1,
    CHECKPOINT_REGISTRY,
)
from pyxis.adapters.checkpoints import CheckpointPolicyLoader
from pyxis.adapters.datasets import GitOutputGuard, PreparedSampleLoader
from pyxis.adapters.evaluation_report import EvaluationMarkdownRenderer
from pyxis.adapters.reward import PairedPageErrorMetric, UnpairedDegradationEstimator
from pyxis.adapters.statistics import RankCorrelation, SummaryStatistics
from pyxis.adapters.storage import AtomicFileWriter
from pyxis.core.data import DataError, Split
from pyxis.core.policy import BASELINE_POLICY_TYPES, BaselinePolicyFactory
from pyxis.core.reward import (
    PairedTerminalReward,
    RewardMode,
    UnpairedTerminalReward,
)
from pyxis.env import REWARD_MODES, PyxisEnv

POLICY_CHOICES = (*BASELINE_POLICY_TYPES, "checkpoint")


class EvaluationStatistics:
    """Aggregate per-page evaluation records into report statistics."""

    def __init__(self):
        self.summary = SummaryStatistics()
        self.rank = RankCorrelation()

    def component_stats(self, pages: list[dict]) -> dict:
        names: list[str] = []
        for page in pages:
            for key in page["reward_components"]:
                if key not in names:
                    names.append(key)
        out = {}
        for name in names:
            values = [
                float(page["reward_components"][name])
                for page in pages
                if name in page["reward_components"]
            ]
            out[name] = self.summary.describe(values)
        return out

    def consistency_summary(self, pages: list[dict]) -> dict:
        paired_pages = [page for page in pages if page.get("consistency") is not None]
        if not paired_pages:
            return {
                "available": False,
                "num_paired_samples": 0,
                "reason": "no clean reference pages in evaluated split",
                "spearman_rank_correlation": None,
                "mean_abs_difference": None,
            }
        paired = [float(page["consistency"]["paired_reward"]) for page in paired_pages]
        unpaired = [
            float(page["consistency"]["unpaired_reward"]) for page in paired_pages
        ]
        correlation = self.rank.spearman(paired, unpaired)
        return {
            "available": True,
            "num_paired_samples": len(paired_pages),
            "spearman_rank_correlation": correlation,
            "mean_abs_difference": float(
                np.mean(np.abs(np.asarray(paired) - np.asarray(unpaired)))
            ),
            "paired_reward_mean": float(np.mean(paired)),
            "unpaired_reward_mean": float(np.mean(unpaired)),
            "note": (
                "rank correlation between paired and unpaired terminal rewards on the "
                "same trajectories; unpaired reward is a proxy, not ground truth"
            ),
        }


class EpisodeRunner:
    """Run one policy rollout in inference mode and collect its trajectory."""

    def run(self, env: PyxisEnv, policy, page_index: int) -> dict:
        observation, info = env.reset(page_index=page_index)
        actions: list[str] = []
        statuses: list[str] = []
        reasons: list[str] = []
        terminal_reward = 0.0
        reward_components: dict = {}
        termination_reason = None
        final_page = None
        while True:
            if getattr(policy, "needs_action_reports", False):
                info = dict(info)
                info["action_reports"] = env.action_reports()
            action = policy.act(observation, info)
            observation, reward, terminated, truncated, info = env.step(action)
            actions.append(info["action"])
            statuses.append(info["action_status"])
            reasons.append(info["reason"])
            if terminated or truncated:
                terminal_reward = float(reward)
                reward_components = dict(info["reward_components"] or {})
                termination_reason = info["termination_reason"]
                final_page = info["final_page"]
                break
        return {
            "actions": actions,
            "statuses": statuses,
            "reasons": reasons,
            "steps_used": int(info["steps_used"]),
            "termination_reason": termination_reason,
            "terminal_reward": terminal_reward,
            "reward_components": reward_components,
            "final_page": final_page,
            "final_plan": [dict(op) for op in info["plan"]],
        }


class ConsistencyScorer:
    """Score one evaluated episode with both paired and unpaired rewards."""

    def for_page(self, sample, episode, env: PyxisEnv, step_cost: float):
        reference = getattr(sample, "reference", None)
        if reference is None:
            return None
        original = np.asarray(sample.image, dtype=np.uint8)
        final_page = episode["final_page"]
        plan = env.state.plan if env.state is not None else None
        history = env.state.action_history if env.state is not None else ()
        paired = PairedTerminalReward(
            PairedPageErrorMetric(), step_cost=step_cost
        ).evaluate(
            original=original,
            final_page=final_page,
            plan=plan,
            action_history=history,
            steps_used=episode["steps_used"],
            reference=np.asarray(reference, dtype=np.uint8),
        )
        unpaired = UnpairedTerminalReward(
            UnpairedDegradationEstimator(), step_cost=step_cost
        ).evaluate(
            original=original,
            final_page=final_page,
            plan=plan,
            action_history=history,
            steps_used=episode["steps_used"],
            reference=None,
        )
        return {
            "paired_reward": float(paired.total),
            "unpaired_reward": float(unpaired.total),
            "paired_quality_gain": float(paired.quality_gain),
            "unpaired_quality_gain": float(unpaired.quality_gain),
        }


class PolicyEvaluator:
    """Evaluate one policy over all samples and summarize its report."""

    def __init__(self):
        self.runner = EpisodeRunner()
        self.consistency_scorer = ConsistencyScorer()
        self.statistics = EvaluationStatistics()

    def summarize(
        self,
        *,
        policy,
        policy_type: str,
        checkpoint_format: str | None,
        env: PyxisEnv,
        samples,
        step_cost: float,
    ) -> dict:
        pages: list[dict] = []
        for index, sample in enumerate(samples):
            episode = self.runner.run(env, policy, index)
            consistency = self.consistency_scorer.for_page(
                sample, episode, env, step_cost
            )
            page_record = {
                "sample_id": sample.id,
                "sample_kind": sample.kind.value,
                "sample_group": sample.group,
                "sample_split": sample.split.value,
                "sample_frozen": bool(sample.frozen),
                "actions": episode["actions"],
                "action_statuses": episode["statuses"],
                "reasons": episode["reasons"],
                "steps_used": episode["steps_used"],
                "termination_reason": episode["termination_reason"],
                "terminal_reward": episode["terminal_reward"],
                "reward_components": episode["reward_components"],
                "final_plan": episode["final_plan"],
                "consistency": consistency,
            }
            pages.append(page_record)

        rewards = [page["terminal_reward"] for page in pages]
        steps = [page["steps_used"] for page in pages]
        termination_counts = Counter(page["termination_reason"] for page in pages)
        status_counts = Counter(
            status for page in pages for status in page["action_statuses"]
        )
        reason_counts = Counter(reason for page in pages for reason in page["reasons"])
        total_actions = sum(len(page["actions"]) for page in pages)
        not_applicable = status_counts.get("not_applicable", 0)
        component_stats = self.statistics.component_stats(pages)
        restoration_metrics = {
            name: stats["mean"] for name, stats in component_stats.items()
        }
        return {
            "name": policy.name,
            "policy_type": policy_type,
            "checkpoint_format": checkpoint_format,
            "num_pages": len(pages),
            "terminal_reward": self.statistics.summary.describe(rewards),
            "reward_components": component_stats,
            "restoration_metrics": restoration_metrics,
            "steps": {
                "mean": float(np.mean(steps)) if steps else None,
                "min": int(min(steps)) if steps else None,
                "max": int(max(steps)) if steps else None,
                "distribution": {
                    str(step): count
                    for step, count in sorted(Counter(steps).items())
                },
            },
            "termination_reasons": dict(sorted(termination_counts.items())),
            "action_status_counts": dict(sorted(status_counts.items())),
            "action_reason_counts": dict(sorted(reason_counts.items())),
            "not_applicable_ratio": (
                float(not_applicable / total_actions) if total_actions else 0.0
            ),
            "not_applicable_count": int(not_applicable),
            "total_actions": int(total_actions),
            "consistency": self.statistics.consistency_summary(pages),
            "per_page": pages,
        }


class DatasetEvaluator:
    """Run one policy in inference mode over a prepared split and write reports."""

    def __init__(self):
        self.loader = PreparedSampleLoader()
        self.output_guard = GitOutputGuard()
        self.checkpoint_loader = CheckpointPolicyLoader()
        self.policy_factory = BaselinePolicyFactory()
        self.policy_evaluator = PolicyEvaluator()
        self.markdown = EvaluationMarkdownRenderer()
        self.writer = AtomicFileWriter()

    def evaluate(
        self,
        *,
        manifest,
        prepared,
        split: str = "test",
        policy: str = "fixed_order",
        checkpoint=None,
        reward_mode: str = "unpaired",
        max_steps: int = 5,
        step_cost: float = 0.0,
        seed: int = 0,
        preview_size: int = 64,
        output,
        allow_research_eval: bool = False,
    ) -> dict:
        if policy not in POLICY_CHOICES:
            raise DataError(
                f"unknown policy {policy!r}; expected one of {', '.join(POLICY_CHOICES)}"
            )
        if reward_mode not in REWARD_MODES:
            raise DataError(
                f"unknown reward_mode {reward_mode!r}; expected one of {REWARD_MODES}"
            )
        try:
            split_value = Split(split)
        except ValueError:
            raise DataError(
                f"unknown split {split!r}; expected one of "
                f"{', '.join(item.value for item in Split)}"
            ) from None
        if int(max_steps) <= 0:
            raise DataError(f"max_steps must be positive, got {max_steps}")
        if float(step_cost) < 0.0:
            raise DataError(f"step_cost must be non-negative, got {step_cost}")
        if int(preview_size) <= 0:
            raise DataError(f"preview_size must be positive, got {preview_size}")
        if policy == "checkpoint" and checkpoint is None:
            raise DataError("--policy checkpoint requires --checkpoint PATH")
        if checkpoint is not None and policy not in ("checkpoint",):
            raise DataError("--checkpoint can only be used with --policy checkpoint")

        output_path = Path(output)
        self.output_guard.ensure_outside_git(output_path)

        samples = self.loader.load(
            manifest,
            prepared,
            split_value,
            allow_research_eval=allow_research_eval,
        )
        if not samples:
            raise DataError(
                f"split {split_value.value!r} has no samples in {prepared}; "
                "nothing to evaluate"
            )

        checkpoint_format = None
        if checkpoint is not None:
            loaded = self.checkpoint_loader.load(checkpoint)
            active_policy = loaded.policy
            checkpoint_format = loaded.format
            training_config = getattr(
                active_policy, "checkpoint_training_config", {}
            )
            if training_config.get("max_steps") is not None and int(
                training_config["max_steps"]
            ) != int(max_steps):
                raise DataError(
                    "checkpoint max_steps "
                    f"({training_config['max_steps']}) differs from --max-steps "
                    f"({max_steps}); use the training value"
                )
        else:
            try:
                active_policy = self.policy_factory.create(policy, seed=seed)
            except ValueError as exc:
                raise DataError(str(exc)) from exc

        if reward_mode == RewardMode.UNPAIRED.value:
            env_samples = [
                sample.without_reference() if hasattr(sample, "reference") else sample
                for sample in samples
            ]
        else:
            env_samples = samples
        try:
            env = PyxisEnv(
                samples=env_samples,
                mode="inference",
                max_steps=int(max_steps),
                preview_size=int(preview_size),
                reward_mode=reward_mode,
                step_cost=float(step_cost),
            )
        except ValueError as exc:
            raise DataError(str(exc)) from exc

        summary = self.policy_evaluator.summarize(
            policy=active_policy,
            policy_type=policy,
            checkpoint_format=checkpoint_format,
            env=env,
            samples=samples,
            step_cost=float(step_cost),
        )
        notes = [
            "Evaluation runs the environment in inference mode: nop terminates the "
            "rollout immediately and max_steps is the safety termination.",
            "Paired terminal reward is reference-based ground truth; unpaired "
            "terminal reward is a proxy estimated without a clean reference and is "
            "not true restoration quality.",
            "Checkpoint loading dispatches on the checkpoint 'format' field; "
            f"registered formats: {', '.join(CHECKPOINT_REGISTRY.formats())}. "
            f"Built-in {CHECKPOINT_FORMAT_V1!r} stores baseline policy specs; "
            "PPO checkpoints register a loader via "
            "pyxis.adapters.checkpoint_registry.CHECKPOINT_REGISTRY.",
        ]
        report = {
            "version": 1,
            "config": {
                "manifest": str(manifest),
                "prepared": str(prepared),
                "split": split_value.value,
                "allow_research_eval": bool(allow_research_eval),
                "policy": policy,
                "reward_mode": reward_mode,
                "max_steps": int(max_steps),
                "step_cost": float(step_cost),
                "seed": int(seed),
                "preview_size": int(preview_size),
                "checkpoint": None if checkpoint is None else str(checkpoint),
                "checkpoint_format": checkpoint_format,
            },
            "policies": [summary],
            "component_directions": {
                "content_penalty": "higher_is_worse_penalty",
                "default": "higher_is_better_gain",
                "step_cost": "higher_is_worse_cost",
            },
            "metric_roles": {
                "paired": "ground_truth",
                "unpaired": "proxy",
            },
            "notes": notes,
        }
        self.writer.write_json(output_path / "report.json", report, ensure_ascii=True)
        self.writer.write_text(
            output_path / "report.md", self.markdown.render(report)
        )
        return report
