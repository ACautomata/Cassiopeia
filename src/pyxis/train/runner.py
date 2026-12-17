"""Training use case: data loading, PPO/baseline loop, artifacts and report."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from pyxis.adapters.checkpoints import CheckpointPolicyLoader
from pyxis.adapters.evaluation import DatasetEvaluator
from pyxis.adapters.datasets import GitOutputGuard, PreparedSampleLoader
from pyxis.adapters.storage import AtomicFileWriter, FileChecksum
from pyxis.core.actions import ACTION_LABELS, RestorationAction
from pyxis.core.data import DataError, Split
from pyxis.core.policy import BaselinePolicyFactory
from pyxis.env import PyxisEnv
from pyxis.policies.checkpoint import PolicyCheckpointStore
from pyxis.policies.visual import VisualActorCritic
from pyxis.train.config import RESUME_COMPAT_FIELDS, TrainConfig
from pyxis.train.ppo import PpoUpdater, RolloutCollector

SMOKE_DISCLAIMER = (
    "Smoke run only: this run verifies that the training loop executes end to end "
    "(reset, fixed-step sampling, PPO update, checkpoint save/load, inference nop "
    "termination and report export). It does not claim convergence or that the "
    "policy is better than baselines or the existing Cassiopeia pipeline."
)
TRAIN_DISCLAIMER = (
    "Training run report: this run records the training loop and its metrics. "
    "It does not claim convergence or that the policy is better than baselines or "
    "the existing Cassiopeia pipeline."
)


class DeterministicSeeder:
    """Seed Python, NumPy and torch RNGs for reproducible runs."""

    def seed(self, seed: int) -> None:
        random.seed(int(seed))
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))


class TrainingReportMarkdownRenderer:
    """Render a training report dict as Markdown."""

    def render(self, report: dict) -> str:
        config = report["config"]
        lines = [
            "# Pyxis training report",
            "",
            f"> {report['disclaimer']}",
            "",
            "## Configuration",
            "",
            f"- reward_mode: `{config['reward_mode']}`",
            f"- reward_mode_role: `{report['reward_mode_role']}`",
            f"- policy_type: `{config['policy_type']}`",
            f"- split: `{config['split']}`",
            f"- seed: `{config['seed']}`",
            f"- max_steps: `{config['max_steps']}`",
            f"- step_cost: `{config['step_cost']}`",
            f"- iterations: `{config['iterations']}`",
            f"- manifest_checksum: `{report['manifest_checksum']}`",
            "",
            "## Training metrics",
            "",
            f"- iterations_completed: `{report['iterations_completed']}`",
        ]
        if report["metrics"]:
            last = report["metrics"][-1]
            lines.extend(
                [
                    f"- last mean_reward: `{last['mean_reward']:.6f}`",
                    f"- last mean_quality_gain: `{last['mean_quality_gain']:.6f}`",
                    f"- last mean_step_cost: `{last['mean_step_cost']:.6f}`",
                    f"- last mean_steps: `{last['mean_steps']:.3f}`",
                    f"- last policy_loss: `{last['policy_loss']:.6f}`",
                    f"- last value_loss: `{last['value_loss']:.6f}`",
                    f"- last entropy: `{last['entropy']:.6f}`",
                ]
            )
        inference = report["inference_check"]
        lines.extend(
            [
                "",
                "## Inference check",
                "",
                f"- checkpoint_reloaded: `{inference['checkpoint_reloaded']}`",
                f"- policy termination_reason: `{inference['policy']['termination_reason']}`",
                f"- policy actions: `{', '.join(inference['policy']['actions'])}`",
                f"- nop termination_reason: `{inference['nop_termination']['termination_reason']}`",
                f"- nop terminated: `{inference['nop_termination']['terminated']}`",
                "",
                "## Artifacts",
                "",
            ]
        )
        for name, path in report["artifacts"].items():
            lines.append(f"- {name}: `{path}`")
        lines.append("")
        return "\n".join(lines)


class InferenceCheckRunner:
    """Reloaded policy rollout in inference mode plus explicit nop termination."""

    def _select_action(self, env, policy, observation, info) -> int:
        if hasattr(policy, "select_action"):
            return policy.select_action(observation, deterministic=True)
        if getattr(policy, "needs_action_reports", False):
            info = dict(info)
            info["action_reports"] = env.action_reports()
        return policy.act(observation, info)

    def run(self, samples, policy, config: TrainConfig) -> dict:
        env = PyxisEnv(
            samples=samples,
            mode="inference",
            max_steps=config.max_steps,
            preview_size=config.preview_size,
            reward_mode=config.reward_mode,
            step_cost=config.step_cost,
        )
        obs, info = env.reset(page_index=0)
        actions: list[str] = []
        statuses: list[str] = []
        reward = 0.0
        step_info: dict = {}
        while True:
            action = self._select_action(env, policy, obs, info)
            obs, reward, terminated, truncated, step_info = env.step(action)
            actions.append(step_info["action"])
            statuses.append(step_info["action_status"])
            if terminated or truncated:
                break
        policy_result = {
            "sample_id": info.get("sample_id"),
            "actions": actions,
            "action_statuses": statuses,
            "steps_used": step_info["steps_used"],
            "termination_reason": step_info["termination_reason"],
            "reward": float(reward),
            "reward_components": step_info["reward_components"],
        }

        nop_env = PyxisEnv(
            samples=samples,
            mode="inference",
            max_steps=config.max_steps,
            preview_size=config.preview_size,
            reward_mode=config.reward_mode,
            step_cost=config.step_cost,
        )
        nop_env.reset(page_index=0)
        _, nop_reward, nop_terminated, nop_truncated, nop_info = nop_env.step(
            RestorationAction.NOP
        )
        nop_result = {
            "action": nop_info["action"],
            "terminated": bool(nop_terminated),
            "truncated": bool(nop_truncated),
            "termination_reason": nop_info["termination_reason"],
            "steps_used": nop_info["steps_used"],
            "reward": float(nop_reward),
        }
        return {
            "checkpoint_reloaded": True,
            "policy": policy_result,
            "nop_termination": nop_result,
        }


class CheckpointMetadataBuilder:
    """Build checkpoint metadata including config, checksum and RNG state."""

    def build(
        self,
        *,
        iteration: int,
        global_step: int,
        best_reward,
        config: TrainConfig,
        manifest_checksum: str,
        rng: np.random.Generator,
    ) -> dict:
        return {
            "iteration": int(iteration),
            "global_step": int(global_step),
            "best_reward": best_reward,
            "config": config.to_dict(),
            "manifest_checksum": manifest_checksum,
            "rng": {
                "torch": torch.get_rng_state(),
                "numpy": rng.bit_generator.state,
                "python": random.getstate(),
            },
        }


class BaselineCheckpointWriter:
    """Write a ``pyxis-policy-v1`` baseline policy checkpoint."""

    def __init__(self):
        self.writer = AtomicFileWriter()

    def payload(self, policy_type: str, seed: int) -> dict:
        if policy_type == "fixed_order":
            spec = {"type": "fixed_order"}
        elif policy_type == "random":
            spec = {"type": "random", "seed": int(seed)}
        elif policy_type == "greedy":
            spec = {"type": "greedy"}
        else:
            raise ValueError(f"unknown baseline policy type {policy_type!r}")
        return {"format": "pyxis-policy-v1", "policy": spec}

    def write(self, path, policy_type: str, seed: int) -> Path:
        return self.writer.write_json(path, self.payload(policy_type, seed))


class TrainingRunner:
    """Run (or resume) PPO or baseline training and write all artifacts."""

    def __init__(self):
        self.output_guard = GitOutputGuard()
        self.loader = PreparedSampleLoader()
        self.policy_factory = BaselinePolicyFactory()
        self.checkpoint_store = PolicyCheckpointStore()
        self.checkpoint_loader = CheckpointPolicyLoader()
        self.evaluator = DatasetEvaluator()

    def _retained_records(self, path: Path, saved_iteration: int) -> list[dict]:
        if not path.is_file():
            return []
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return [
            record
            for record in records
            if int(record["iteration"]) <= int(saved_iteration)
        ]

    def _zero_update_stats(self) -> dict:
        return {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "clip_fraction": 0.0,
        }

    def run(self, config: TrainConfig, *, resume_checkpoint=None) -> dict:
        seeder = DeterministicSeeder()
        collector = RolloutCollector()
        updater = PpoUpdater()
        baseline_writer = BaselineCheckpointWriter()
        metadata_builder = CheckpointMetadataBuilder()
        inference_runner = InferenceCheckRunner()
        markdown = TrainingReportMarkdownRenderer()
        writer = AtomicFileWriter()
        config.validate()
        manifest_checksum = FileChecksum.sha256(config.manifest)
        prepared_splits_path = Path(config.prepared) / "splits.json"
        prepared_splits_checksum = (
            FileChecksum.sha256(prepared_splits_path)
            if prepared_splits_path.is_file()
            else None
        )
        is_ppo = config.policy_type == "ppo"
        if resume_checkpoint is not None and not is_ppo:
            raise ValueError("resume is only supported for PPO policy training")

        loaded = None
        saved_meta: dict = {}
        saved_iteration = 0
        if resume_checkpoint is not None:
            loaded = self.checkpoint_store.load(resume_checkpoint)
            saved_meta = loaded.metadata
            saved_config = TrainConfig.from_dict(saved_meta.get("config", {}))
            for name in RESUME_COMPAT_FIELDS:
                if getattr(config, name) != getattr(saved_config, name):
                    raise ValueError(
                        f"resume config mismatch for {name!r}: checkpoint has "
                        f"{getattr(saved_config, name)!r}, got {getattr(config, name)!r}"
                    )
            if saved_meta.get("manifest_checksum") != manifest_checksum:
                raise ValueError(
                    "resume manifest checksum differs from the checkpoint; "
                    "refusing to resume on different data"
                )
            saved_iteration = int(saved_meta.get("iteration", 0))
            if int(config.iterations) < saved_iteration:
                raise ValueError(
                    f"iterations ({config.iterations}) is less than the checkpoint "
                    f"iteration ({saved_iteration})"
                )

        self.output_guard.ensure_outside_git(config.output)
        output = Path(config.output)
        output.mkdir(parents=True, exist_ok=True)

        samples = self.loader.load(config.manifest, config.prepared, config.split)
        if not samples:
            raise DataError(f"no samples found in split {config.split!r}")
        if config.reward_mode == "unpaired":
            if any(hasattr(sample, "reference") for sample in samples):
                raise DataError(
                    "unpaired reward mode requires unpaired samples without reference pages"
                )
        elif any(not hasattr(sample, "reference") for sample in samples):
            raise DataError(
                "paired reward mode requires paired samples with clean reference pages"
            )

        seeder.seed(config.seed)
        rng = np.random.default_rng(config.seed)
        optimizer = None
        if loaded is not None:
            policy = loaded.policy
            optimizer = torch.optim.Adam(
                policy.parameters(), lr=config.learning_rate, eps=1e-5
            )
            if loaded.optimizer_state is not None:
                optimizer.load_state_dict(loaded.optimizer_state)
            rng_state = saved_meta.get("rng") or {}
            if "numpy" in rng_state:
                rng.bit_generator.state = rng_state["numpy"]
            if "torch" in rng_state:
                torch.set_rng_state(rng_state["torch"])
            if "python" in rng_state:
                random.setstate(rng_state["python"])
            start_iteration = saved_iteration + 1
            best_reward = saved_meta.get("best_reward")
            global_step = int(saved_meta.get("global_step", 0))
        elif is_ppo:
            policy = VisualActorCritic(
                preview_size=config.preview_size,
                max_steps=config.max_steps,
                hidden_dim=config.hidden_dim,
            )
            optimizer = torch.optim.Adam(
                policy.parameters(), lr=config.learning_rate, eps=1e-5
            )
            start_iteration = 1
            best_reward = None
            global_step = 0
        else:
            policy = self.policy_factory.create(config.policy_type, seed=config.seed)
            start_iteration = 1
            best_reward = None
            global_step = 0

        env = PyxisEnv(
            samples=samples,
            mode="train",
            max_steps=config.max_steps,
            preview_size=config.preview_size,
            reward_mode=config.reward_mode,
            step_cost=config.step_cost,
        )

        validation_samples = []
        selection_split = config.split
        selection_fallback = None
        if config.split != Split.VAL.value:
            prepared_path = Path(config.prepared) / "splits.json"
            has_val_split = False
            if prepared_path.is_file():
                payload = json.loads(prepared_path.read_text(encoding="utf-8"))
                has_val_split = bool(payload.get("splits", {}).get("val"))
            if has_val_split:
                validation_samples = self.loader.load(
                    config.manifest, config.prepared, Split.VAL.value
                )
                selection_split = Split.VAL.value
            else:
                selection_fallback = "train_batch_no_val_split"
        metrics_path = output / "metrics.jsonl"
        trajectories_path = output / "trajectories.jsonl"
        metrics_history = self._retained_records(metrics_path, saved_iteration)
        trajectory_history = self._retained_records(
            trajectories_path, saved_iteration
        )
        for path, records in (
            (metrics_path, metrics_history),
            (trajectories_path, trajectory_history),
        ):
            path.write_text(
                "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
                encoding="utf-8",
            )

        policy_config = (
            policy.architecture()
            if hasattr(policy, "architecture")
            else {"type": config.policy_type}
        )
        snapshot = {
            "config": config.to_dict(),
            "manifest_checksum": manifest_checksum,
            "prepared_splits_checksum": prepared_splits_checksum,
            "seed": config.seed,
            "smoke_run": bool(config.smoke),
            "resumed_from": str(resume_checkpoint) if resume_checkpoint else None,
            "start_iteration": start_iteration,
            "policy_config": policy_config,
        }
        writer.write_json(output / "config.json", snapshot)

        latest_path = output / "checkpoint_latest.pt"
        best_path = output / "checkpoint_best.pt"
        if loaded is not None and not best_path.is_file():
            saved_output = str(saved_meta.get("config", {}).get("output", ""))
            same_output = Path(saved_output).resolve() == output.resolve()
            if same_output and best_reward is not None:
                best_path.write_bytes(Path(resume_checkpoint).read_bytes())
            elif not same_output:
                # A different run directory has no checkpoint for the recorded
                # historical best; select this run's next evaluation afresh.
                best_reward = None
        last_iteration = saved_iteration if loaded is not None else 0

        for iteration in range(start_iteration, int(config.iterations) + 1):
            page_indices = rng.integers(
                0, len(samples), size=int(config.pages_per_iteration)
            )
            batch, trajectories = collector.collect(
                env, policy, page_indices, config, iteration
            )
            if is_ppo:
                update_stats = updater.update(policy, optimizer, batch, config, rng)
            else:
                update_stats = self._zero_update_stats()
            global_step += int(len(batch["actions"]))

            terminal_rewards = [record["reward"] for record in trajectories]
            quality_gains = [
                float((record["reward_components"] or {}).get("quality_gain", 0.0))
                for record in trajectories
            ]
            step_costs = [
                float((record["reward_components"] or {}).get("step_cost", 0.0))
                for record in trajectories
            ]
            action_counts = {label: 0 for label in ACTION_LABELS}
            for record in trajectories:
                for label in record["actions"]:
                    action_counts[label] += 1
            mean_reward = (
                float(np.mean(terminal_rewards)) if terminal_rewards else 0.0
            )
            validation_reward = None
            selection_reward = mean_reward
            selection_due = iteration % int(config.validation_interval) == 0
            if selection_due:
                if validation_samples:
                    evaluation_checkpoint = output / "validation_current.pt"
                    if is_ppo:
                        evaluation_metadata = metadata_builder.build(
                            iteration=iteration,
                            global_step=global_step,
                            best_reward=best_reward,
                            config=config,
                            manifest_checksum=manifest_checksum,
                            rng=rng,
                        )
                        self.checkpoint_store.save(
                            evaluation_checkpoint,
                            policy=policy,
                            optimizer=optimizer,
                            metadata=evaluation_metadata,
                        )
                    else:
                        baseline_writer.write(
                            evaluation_checkpoint, config.policy_type, config.seed
                        )
                    evaluation = self.evaluator.evaluate(
                        manifest=config.manifest,
                        prepared=config.prepared,
                        split=Split.VAL.value,
                        policy="checkpoint",
                        checkpoint=evaluation_checkpoint,
                        reward_mode=config.reward_mode,
                        max_steps=config.max_steps,
                        step_cost=config.step_cost,
                        seed=config.seed,
                        preview_size=config.preview_size,
                        output=output / "validation" / f"iteration-{iteration:06d}",
                    )
                    validation_reward = float(
                        evaluation["policies"][0]["terminal_reward"]["mean"]
                    )
                    selection_reward = validation_reward
            metric = {
                "iteration": int(iteration),
                "global_step": int(global_step),
                "pages": len(trajectories),
                "mean_reward": mean_reward,
                "validation_reward": validation_reward,
                "best_selection_reward": selection_reward,
                "best_selection_split": selection_split,
                "mean_quality_gain": (
                    float(np.mean(quality_gains)) if quality_gains else 0.0
                ),
                "mean_step_cost": (
                    float(np.mean(step_costs)) if step_costs else 0.0
                ),
                "mean_steps": (
                    float(np.mean([record["steps_used"] for record in trajectories]))
                    if trajectories
                    else 0.0
                ),
                "action_counts": action_counts,
                **update_stats,
            }
            metrics_history.append(metric)
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metric, sort_keys=True) + "\n")
            with trajectories_path.open("a", encoding="utf-8") as handle:
                for record in trajectories:
                    handle.write(json.dumps(record, sort_keys=True) + "\n")

            improved = selection_due and (
                best_reward is None or selection_reward > float(best_reward)
            )
            if improved:
                best_reward = selection_reward
            if is_ppo:
                metadata = metadata_builder.build(
                    iteration=iteration,
                    global_step=global_step,
                    best_reward=best_reward,
                    config=config,
                    manifest_checksum=manifest_checksum,
                    rng=rng,
                )
                self.checkpoint_store.save(
                    latest_path, policy=policy, optimizer=optimizer, metadata=metadata
                )
                if improved:
                    self.checkpoint_store.save(
                        best_path, policy=policy, optimizer=optimizer, metadata=metadata
                    )
            else:
                baseline_writer.write(
                    latest_path, config.policy_type, config.seed
                )
                if improved:
                    baseline_writer.write(
                        best_path, config.policy_type, config.seed
                    )
            last_iteration = iteration

        if not latest_path.is_file():
            if is_ppo:
                metadata = metadata_builder.build(
                    iteration=last_iteration,
                    global_step=global_step,
                    best_reward=best_reward,
                    config=config,
                    manifest_checksum=manifest_checksum,
                    rng=rng,
                )
                self.checkpoint_store.save(
                    latest_path, policy=policy, optimizer=optimizer, metadata=metadata
                )
            else:
                baseline_writer.write(
                    latest_path, config.policy_type, config.seed
                )
        if not best_path.is_file():
            if is_ppo:
                best_metadata = metadata_builder.build(
                    iteration=last_iteration,
                    global_step=global_step,
                    best_reward=best_reward,
                    config=config,
                    manifest_checksum=manifest_checksum,
                    rng=rng,
                )
                self.checkpoint_store.save(
                    best_path, policy=policy, optimizer=optimizer, metadata=best_metadata
                )
            else:
                baseline_writer.write(best_path, config.policy_type, config.seed)

        if is_ppo:
            reloaded_policy = self.checkpoint_store.load(latest_path).policy
        else:
            reloaded_policy = self.checkpoint_loader.load(latest_path).policy
        inference_check = inference_runner.run(samples, reloaded_policy, config)

        report = {
            "smoke_run": bool(config.smoke),
            "disclaimer": SMOKE_DISCLAIMER if config.smoke else TRAIN_DISCLAIMER,
            "reward_mode_role": (
                "ground_truth" if config.reward_mode == "paired" else "proxy"
            ),
            "reward_mode_note": (
                "Paired terminal reward is reference-based ground truth."
                if config.reward_mode == "paired"
                else "Unpaired terminal reward is a proxy estimated without a clean "
                "reference; it is not true restoration quality."
            ),
            "config": config.to_dict(),
            "manifest_checksum": manifest_checksum,
            "prepared_splits_checksum": prepared_splits_checksum,
            "iterations_completed": int(last_iteration),
            "metrics": metrics_history,
            "checkpoint": {
                "latest": str(latest_path),
                "best": str(best_path),
                "best_reward": best_reward,
                "selection_split": selection_split,
                "selection_fallback": selection_fallback,
            },
            "resume": {
                "resumed_from": str(resume_checkpoint) if resume_checkpoint else None,
                "start_iteration": int(start_iteration),
            },
            "inference_check": inference_check,
            "artifacts": {
                "config": str(output / "config.json"),
                "metrics": str(metrics_path),
                "trajectories": str(trajectories_path),
                "checkpoint_latest": str(latest_path),
                "checkpoint_best": str(best_path),
                "report_json": str(output / "report.json"),
                "report_md": str(output / "report.md"),
            },
        }
        writer.write_json(output / "report.json", report)
        writer.write_text(
            output / "report.md", markdown.render(report)
        )
        return report
