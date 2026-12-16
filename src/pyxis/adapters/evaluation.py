"""Outer evaluation adapter: run policies in inference mode and build reports."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from pyxis.adapters.checkpoints import (
    CHECKPOINT_FORMAT_V1,
    load_checkpoint_policy,
    registered_checkpoint_formats,
)
from pyxis.adapters.datasets import ensure_output_outside_git, load_prepared_samples
from pyxis.adapters.reward import PairedPageErrorMetric, UnpairedDegradationEstimator
from pyxis.core.data import DataError, Split
from pyxis.core.policy import BASELINE_POLICY_TYPES, make_baseline_policy
from pyxis.core.reward import PairedTerminalReward, UnpairedTerminalReward
from pyxis.env import REWARD_MODES, PyxisEnv

POLICY_CHOICES = (*BASELINE_POLICY_TYPES, "checkpoint")


def _stats(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "min": None, "max": None, "std": None}
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "std": float(arr.std()),
    }


def _component_stats(pages: list[dict]) -> dict:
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
        out[name] = _stats(values)
    return out


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    try:
        from scipy.stats import spearmanr

        result = spearmanr(xs, ys)
        value = float(result.statistic)
    except Exception:
        return None
    return value if math.isfinite(value) else None


def _consistency_summary(pages: list[dict]) -> dict:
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
    unpaired = [float(page["consistency"]["unpaired_reward"]) for page in paired_pages]
    correlation = _spearman(paired, unpaired)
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


def _run_episode(env: PyxisEnv, policy, page_index: int):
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


def _consistency_for_page(sample, episode, env: PyxisEnv, step_cost: float):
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


def _summarize_policy(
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
        episode = _run_episode(env, policy, index)
        consistency = _consistency_for_page(sample, episode, env, step_cost)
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
    component_stats = _component_stats(pages)
    restoration_metrics = {
        name: stats["mean"] for name, stats in component_stats.items()
    }
    return {
        "name": policy.name,
        "policy_type": policy_type,
        "checkpoint_format": checkpoint_format,
        "num_pages": len(pages),
        "terminal_reward": _stats(rewards),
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
        "consistency": _consistency_summary(pages),
        "per_page": pages,
    }


def _format_value(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def render_markdown(report: dict) -> str:
    config = report["config"]
    lines = [
        "# Pyxis evaluation report",
        "",
        "## Configuration",
        "",
        f"- policy: `{config['policy']}`",
        f"- reward mode: `{config['reward_mode']}`",
        f"- split: `{config['split']}`",
        f"- max steps: {config['max_steps']}",
        f"- step cost: {config['step_cost']}",
        f"- seed: {config['seed']}",
        f"- manifest: `{config['manifest']}`",
        f"- prepared: `{config['prepared']}`",
        f"- checkpoint: `{config['checkpoint']}`",
        f"- checkpoint format: `{config['checkpoint_format']}`",
        "",
    ]
    for policy in report["policies"]:
        lines.extend(
            [
                f"## Policy: {policy['name']}",
                "",
                f"- policy type: `{policy['policy_type']}`",
                f"- pages evaluated: {policy['num_pages']}",
                f"- terminal reward mean: {_format_value(policy['terminal_reward']['mean'])}",
                f"- terminal reward std: {_format_value(policy['terminal_reward']['std'])}",
                f"- steps mean: {_format_value(policy['steps']['mean'])}",
                f"- steps min/max: {_format_value(policy['steps']['min'])} / "
                f"{_format_value(policy['steps']['max'])}",
                f"- not_applicable ratio: {_format_value(policy['not_applicable_ratio'])}",
                "",
                "### Terminal reward components (mean)",
                "",
                "| component | mean | min | max |",
                "| --- | --- | --- | --- |",
            ]
        )
        for name, stats in policy["reward_components"].items():
            lines.append(
                f"| {name} | {_format_value(stats['mean'])} | "
                f"{_format_value(stats['min'])} | {_format_value(stats['max'])} |"
            )
        lines.extend(
            [
                "",
                "### Restoration metrics (mean)",
                "",
                "| metric | mean |",
                "| --- | --- |",
            ]
        )
        for name, value in policy["restoration_metrics"].items():
            lines.append(f"| {name} | {_format_value(value)} |")
        lines.extend(
            [
                "",
                "### Steps distribution",
                "",
                "| steps | pages |",
                "| --- | --- |",
            ]
        )
        for step, count in policy["steps"]["distribution"].items():
            lines.append(f"| {step} | {count} |")
        lines.extend(
            [
                "",
                "### Termination reasons",
                "",
                "| reason | pages |",
                "| --- | --- |",
            ]
        )
        for reason, count in policy["termination_reasons"].items():
            lines.append(f"| {reason} | {count} |")
        lines.extend(
            [
                "",
                "### Action status counts",
                "",
                "| status | actions |",
                "| --- | --- |",
            ]
        )
        for status, count in policy["action_status_counts"].items():
            lines.append(f"| {status} | {count} |")
        consistency = policy["consistency"]
        lines.extend(
            [
                "",
                "### Paired / unpaired consistency",
                "",
                f"- available: {consistency['available']}",
                f"- paired samples: {consistency['num_paired_samples']}",
                f"- spearman rank correlation: "
                f"{_format_value(consistency.get('spearman_rank_correlation'))}",
                f"- mean absolute difference: "
                f"{_format_value(consistency.get('mean_abs_difference'))}",
            ]
        )
        if consistency.get("reason"):
            lines.append(f"- reason: {consistency['reason']}")
        if consistency.get("note"):
            lines.append(f"- note: {consistency['note']}")
        lines.extend(
            [
                "",
                "### Per-page trajectories",
                "",
                "| sample | steps | termination | reward | actions |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for page in policy["per_page"]:
            lines.append(
                f"| {page['sample_id']} | {page['steps_used']} | "
                f"{page['termination_reason']} | "
                f"{_format_value(page['terminal_reward'])} | "
                f"{', '.join(page['actions'])} |"
            )
        lines.append("")
    if report.get("notes"):
        lines.extend(["## Notes", ""])
        for note in report["notes"]:
            lines.append(f"- {note}")
        lines.append("")
    return "\n".join(lines)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def evaluate_dataset(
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
) -> dict:
    """Run one policy in inference mode over a prepared split and write reports."""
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
        raise DataError(
            "--checkpoint can only be used with --policy checkpoint"
        )

    output_path = Path(output)
    ensure_output_outside_git(output_path)

    samples = load_prepared_samples(manifest, prepared, split_value)
    if not samples:
        raise DataError(
            f"split {split_value.value!r} has no samples in {prepared}; "
            "nothing to evaluate"
        )

    checkpoint_format = None
    if checkpoint is not None:
        loaded = load_checkpoint_policy(checkpoint)
        active_policy = loaded.policy
        checkpoint_format = loaded.format
    else:
        try:
            active_policy = make_baseline_policy(policy, seed=seed)
        except ValueError as exc:
            raise DataError(str(exc)) from exc

    try:
        env = PyxisEnv(
            samples=samples,
            mode="inference",
            max_steps=int(max_steps),
            preview_size=int(preview_size),
            reward_mode=reward_mode,
            step_cost=float(step_cost),
        )
    except ValueError as exc:
        raise DataError(str(exc)) from exc

    summary = _summarize_policy(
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
        f"registered formats: {', '.join(registered_checkpoint_formats())}. "
        f"Built-in {CHECKPOINT_FORMAT_V1!r} stores baseline policy specs; "
        "PPO checkpoints register a loader via "
        "pyxis.adapters.checkpoints.register_checkpoint_loader.",
    ]
    report = {
        "version": 1,
        "config": {
            "manifest": str(manifest),
            "prepared": str(prepared),
            "split": split_value.value,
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
        "metric_roles": {
            "paired": "ground_truth",
            "unpaired": "proxy",
        },
        "notes": notes,
    }
    _write_text(
        output_path / "report.json",
        json.dumps(report, indent=2, sort_keys=True) + "\n",
    )
    _write_text(output_path / "report.md", render_markdown(report))
    return report
