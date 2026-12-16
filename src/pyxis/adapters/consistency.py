"""Outer adapter: paired/unpaired rank-consistency validation on frozen pages.

Unpaired terminal reward is a proxy metric estimated without a clean reference.
This module compares it against the paired reference-based ground-truth metric
on frozen paired pages that were not used for training, and reports grouped
sample counts, rank-correlation metrics and concrete failure cases. It never
labels the unpaired proxy as true restoration quality.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from pyxis.adapters.checkpoints import load_checkpoint_policy
from pyxis.adapters.datasets import ensure_output_outside_git, load_prepared_samples
from pyxis.adapters.reward import PairedPageErrorMetric, UnpairedDegradationEstimator
from pyxis.core.actions import RestorationAction
from pyxis.core.data import DataError, Split
from pyxis.core.plan import RestorationPlan
from pyxis.core.policy import BASELINE_POLICY_TYPES, make_baseline_policy
from pyxis.core.reward import PairedTerminalReward, UnpairedTerminalReward
from pyxis.env import PyxisEnv

DEFAULT_CONSISTENCY_POLICIES = ("fixed_order", "greedy", "random")
DEFAULT_MIN_SPEARMAN = 0.5
ACTION_CANDIDATES = (
    RestorationAction.FLAT,
    RestorationAction.CURVED,
    RestorationAction.CREASE,
    RestorationAction.PHOTO,
)
UNPAIRED_METRIC_ROLE = "proxy"
PAIRED_METRIC_ROLE = "ground_truth"
QUALITY_CLAIM = "unpaired_reward_is_a_proxy_not_true_restoration_quality"
PROXY_NOTE = (
    "Unpaired quality gain is a proxy metric estimated without a clean reference; "
    "it is not a direct measurement of true restoration quality. Paired quality "
    "gain on frozen paired pages is the reference-based ground truth used for "
    "this rank-consistency check."
)
INCONSISTENT_WARNING = (
    "Rank consistency check failed: the unpaired proxy metric disagrees with "
    "paired ground-truth quality on this frozen paired split. Do not interpret "
    "unpaired reward or unpaired quality gain as true restoration quality."
)


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    try:
        from scipy.stats import spearmanr

        value = float(spearmanr(xs, ys).statistic)
    except Exception:
        return None
    return value if math.isfinite(value) else None


def _kendall(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    try:
        from scipy.stats import kendalltau

        value = float(kendalltau(xs, ys).statistic)
    except Exception:
        return None
    return value if math.isfinite(value) else None


def _rollout_policy(env: PyxisEnv, policy, page_index: int) -> dict:
    observation, info = env.reset(page_index=page_index)
    while True:
        if getattr(policy, "needs_action_reports", False):
            info = dict(info)
            info["action_reports"] = env.action_reports()
        action = policy.act(observation, info)
        observation, _reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return {
                "final_page": info["final_page"],
                "plan": env.state.plan,
                "action_history": env.state.action_history,
                "steps_used": int(info["steps_used"]),
            }


def _action_candidate(env: PyxisEnv, action: RestorationAction, page_index: int) -> dict:
    env.reset(page_index=page_index)
    _obs, _reward, _terminated, _truncated, info = env.step(action)
    return {
        "final_page": info["final_page"],
        "plan": env.state.plan,
        "action_history": env.state.action_history,
        "steps_used": int(info["steps_used"]),
    }


def _original_candidate(sample) -> dict:
    return {
        "final_page": np.array(sample.image, dtype=np.uint8, copy=True),
        "plan": RestorationPlan(),
        "action_history": (),
        "steps_used": 0,
    }


def _score_candidate(
    *,
    sample,
    candidate_name: str,
    result: dict,
    paired_reward: PairedTerminalReward,
    unpaired_reward: UnpairedTerminalReward,
) -> dict:
    original = np.asarray(sample.image, dtype=np.uint8)
    final_page = np.asarray(result["final_page"], dtype=np.uint8)
    reference = np.asarray(sample.reference, dtype=np.uint8)
    paired = paired_reward.evaluate(
        original=original,
        final_page=final_page,
        plan=result["plan"],
        action_history=result["action_history"],
        steps_used=result["steps_used"],
        reference=reference,
    )
    unpaired = unpaired_reward.evaluate(
        original=original,
        final_page=final_page,
        plan=result["plan"],
        action_history=result["action_history"],
        steps_used=result["steps_used"],
        reference=None,
    )
    return {
        "candidate": candidate_name,
        "steps_used": int(result["steps_used"]),
        "paired_quality_gain": float(paired.quality_gain),
        "unpaired_quality_gain": float(unpaired.quality_gain),
        "paired_total": float(paired.total),
        "unpaired_total": float(unpaired.total),
    }


def _top_candidate(candidates: list[dict], key: str) -> dict:
    best = candidates[0]
    for item in candidates[1:]:
        if float(item[key]) > float(best[key]):
            best = item
    return best


def _page_analysis(sample, candidates: list[dict]) -> tuple[dict, list[dict], dict]:
    paired = [item["paired_quality_gain"] for item in candidates]
    unpaired = [item["unpaired_quality_gain"] for item in candidates]
    top_paired = _top_candidate(candidates, "paired_quality_gain")
    top_unpaired = _top_candidate(candidates, "unpaired_quality_gain")

    direction_failures: list[dict] = []
    proxy_positive_truth_negative = 0
    for item in candidates:
        p = item["paired_quality_gain"]
        u = item["unpaired_quality_gain"]
        if u > 1e-9 and p < -1e-9:
            proxy_positive_truth_negative += 1
        if (u > 1e-9 and p < -1e-9) or (p > 1e-9 and u < -1e-9):
            direction_failures.append(
                {
                    "type": "direction_disagreement",
                    "sample_id": sample.id,
                    "group": sample.group,
                    "candidate": item["candidate"],
                    "paired_quality_gain": p,
                    "unpaired_quality_gain": u,
                    "detail": (
                        "unpaired proxy reports improvement while paired ground truth "
                        "reports degradation"
                        if u > 0
                        else "paired ground truth reports improvement while unpaired "
                        "proxy reports degradation"
                    ),
                }
            )

    inversions: list[dict] = []
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            a = candidates[i]
            b = candidates[j]
            dp = a["paired_quality_gain"] - b["paired_quality_gain"]
            du = a["unpaired_quality_gain"] - b["unpaired_quality_gain"]
            if (dp > 1e-9 and du < -1e-9) or (dp < -1e-9 and du > 1e-9):
                inversions.append(
                    {
                        "type": "rank_inversion",
                        "sample_id": sample.id,
                        "group": sample.group,
                        "candidates": [a["candidate"], b["candidate"]],
                        "paired_quality_gain": [
                            a["paired_quality_gain"],
                            b["paired_quality_gain"],
                        ],
                        "unpaired_quality_gain": [
                            a["unpaired_quality_gain"],
                            b["unpaired_quality_gain"],
                        ],
                        "paired_difference": abs(dp),
                        "unpaired_difference": abs(du),
                    }
                )

    top1_failure = None
    if top_paired["candidate"] != top_unpaired["candidate"]:
        top1_failure = {
            "type": "top1_disagreement",
            "sample_id": sample.id,
            "group": sample.group,
            "top_paired_candidate": top_paired["candidate"],
            "top_unpaired_candidate": top_unpaired["candidate"],
            "paired_quality_gain": {
                "top_paired": top_paired["paired_quality_gain"],
                "top_unpaired": top_unpaired["paired_quality_gain"],
            },
            "unpaired_quality_gain": {
                "top_paired": top_paired["unpaired_quality_gain"],
                "top_unpaired": top_unpaired["unpaired_quality_gain"],
            },
        }

    page = {
        "sample_id": sample.id,
        "group": sample.group,
        "frozen": bool(sample.frozen),
        "num_candidates": len(candidates),
        "spearman_rank_correlation": _spearman(paired, unpaired),
        "kendall_tau": _kendall(paired, unpaired),
        "mean_abs_difference": float(
            np.mean(np.abs(np.asarray(paired) - np.asarray(unpaired)))
        ),
        "top_paired_candidate": top_paired["candidate"],
        "top_unpaired_candidate": top_unpaired["candidate"],
        "direction_disagreement_count": len(direction_failures),
        "proxy_positive_truth_negative_count": proxy_positive_truth_negative,
        "rank_inversion_count": len(inversions),
        "top1_disagreement": top1_failure is not None,
        "candidates": candidates,
    }
    stats = {
        "direction_disagreement_count": len(direction_failures),
        "proxy_positive_truth_negative_count": proxy_positive_truth_negative,
        "rank_inversion_count": len(inversions),
        "top1_disagreement": top1_failure is not None,
    }
    failures = list(direction_failures)
    if top1_failure is not None:
        failures.append(top1_failure)
    return page, failures, stats


def _group_summary(group: str, pages: list[dict], failures: list[dict]) -> dict:
    observations = [item for page in pages for item in page["candidates"]]
    paired = [item["paired_quality_gain"] for item in observations]
    unpaired = [item["unpaired_quality_gain"] for item in observations]
    group_failures = [f for f in failures if f.get("group") == group]
    return {
        "group": group,
        "num_pages": len(pages),
        "num_candidates": len(pages[0]["candidates"]) if pages else 0,
        "num_observations": len(observations),
        "spearman_rank_correlation": _spearman(paired, unpaired),
        "kendall_tau": _kendall(paired, unpaired),
        "mean_abs_difference": (
            float(np.mean(np.abs(np.asarray(paired) - np.asarray(unpaired))))
            if observations
            else None
        ),
        "direction_disagreement_count": sum(
            page["direction_disagreement_count"] for page in pages
        ),
        "proxy_positive_truth_negative_count": sum(
            page["proxy_positive_truth_negative_count"] for page in pages
        ),
        "top1_disagreement_count": sum(
            1 for page in pages if page["top1_disagreement"]
        ),
        "rank_inversion_count": sum(
            page["rank_inversion_count"] for page in pages
        ),
        "failure_case_count": len(group_failures),
    }


def _render_markdown(report: dict) -> str:
    config = report["config"]
    summary = report["summary"]
    lines = [
        "# Pyxis paired/unpaired consistency report",
        "",
        "## Metric roles",
        "",
        f"- paired metric role: `{summary['paired_metric_role']}` "
        "(reference-based ground truth on frozen paired pages)",
        f"- unpaired metric role: `{summary['unpaired_metric_role']}` "
        "(proxy estimated without a clean reference; not true restoration quality)",
        f"- quality claim: `{summary['quality_claim']}`",
        "",
    ]
    if summary.get("warning"):
        lines.extend([f"> **Warning:** {summary['warning']}", ""])
    lines.extend(
        [
            "## Configuration",
            "",
            f"- split: `{config['split']}`",
            f"- max steps: {config['max_steps']}",
            f"- preview size: {config['preview_size']}",
            f"- seed: {config['seed']}",
            f"- policies: `{', '.join(config['policies'])}`",
            f"- checkpoints: `{', '.join(config['checkpoints']) or '(none)'}`",
            f"- min spearman: {config['min_spearman']}",
            "",
            "## Summary",
            "",
            f"- verdict: `{summary['verdict']}`",
            f"- pages: {summary['num_pages']}",
            f"- groups: {summary['num_groups']}",
            f"- candidates per page: {summary['num_candidates_per_page']}",
            f"- observations: {summary['num_observations']}",
            f"- spearman rank correlation: "
            f"{_fmt(summary['spearman_rank_correlation'])}",
            f"- kendall tau: {_fmt(summary['kendall_tau'])}",
            f"- mean absolute difference: {_fmt(summary['mean_abs_difference'])}",
            f"- direction disagreements: {summary['direction_disagreement_count']}",
            f"- proxy-positive/truth-negative: "
            f"{summary['proxy_positive_truth_negative_count']}",
            f"- top-1 disagreements: {summary['top1_disagreement_count']}",
            f"- rank inversions: {summary['rank_inversion_count']}",
            "",
            f"- note: {summary['note']}",
            "",
            "## Group sample counts and correlations",
            "",
            "| group | pages | candidates | observations | spearman | kendall | "
            "direction disagreements | top-1 disagreements |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for group in report["groups"]:
        lines.append(
            f"| {group['group']} | {group['num_pages']} | "
            f"{group['num_candidates']} | {group['num_observations']} | "
            f"{_fmt(group['spearman_rank_correlation'])} | "
            f"{_fmt(group['kendall_tau'])} | "
            f"{group['direction_disagreement_count']} | "
            f"{group['top1_disagreement_count']} |"
        )
    lines.extend(
        [
            "",
            "## Failure cases",
            "",
            "| type | sample | group | candidates | paired gain | unpaired gain |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    if not report["failure_cases"]:
        lines.append("| (none) | - | - | - | - | - |")
    for failure in report["failure_cases"]:
        candidates = failure.get("candidate")
        if candidates is None:
            candidates = failure.get("candidates")
        if candidates is None:
            candidates = [
                failure.get("top_paired_candidate"),
                failure.get("top_unpaired_candidate"),
            ]
        if isinstance(candidates, str):
            candidates_text = candidates
        else:
            candidates_text = ", ".join(str(item) for item in candidates)
        paired = failure.get("paired_quality_gain")
        unpaired = failure.get("unpaired_quality_gain")
        lines.append(
            f"| {failure['type']} | {failure['sample_id']} | "
            f"{failure['group']} | {candidates_text} | "
            f"{_fmt_values(paired)} | {_fmt_values(unpaired)} |"
        )
    lines.extend(
        [
            "",
            "## Per-page candidates",
            "",
            "| sample | group | candidate | steps | paired quality gain | "
            "unpaired quality gain |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for page in report["per_page"]:
        for item in page["candidates"]:
            lines.append(
                f"| {page['sample_id']} | {page['group']} | "
                f"{item['candidate']} | {item['steps_used']} | "
                f"{_fmt(item['paired_quality_gain'])} | "
                f"{_fmt(item['unpaired_quality_gain'])} |"
            )
    lines.append("")
    return "\n".join(lines)


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _fmt_values(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, dict):
        return ", ".join(f"{key}={_fmt(val)}" for key, val in value.items())
    if isinstance(value, (list, tuple)):
        return ", ".join(_fmt(item) for item in value)
    return _fmt(value)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _resolve_policies(policies) -> tuple[str, ...]:
    if policies is None:
        return DEFAULT_CONSISTENCY_POLICIES
    if isinstance(policies, str):
        names = tuple(item.strip() for item in policies.split(",") if item.strip())
    else:
        names = tuple(policies)
    if not names:
        raise DataError("consistency requires at least one policy")
    for name in names:
        if name not in BASELINE_POLICY_TYPES:
            raise DataError(
                f"unknown policy {name!r}; expected one of "
                f"{', '.join(BASELINE_POLICY_TYPES)}"
            )
    return names


def run_consistency_validation(
    *,
    manifest,
    prepared,
    split: str = "test",
    policies=DEFAULT_CONSISTENCY_POLICIES,
    checkpoints=None,
    max_steps: int = 5,
    preview_size: int = 64,
    seed: int = 0,
    min_spearman: float = DEFAULT_MIN_SPEARMAN,
    output,
) -> dict:
    """Compare unpaired proxy and paired ground-truth rankings on frozen pages."""
    try:
        split_value = Split(split)
    except ValueError:
        raise DataError(
            f"unknown split {split!r}; expected one of "
            f"{', '.join(item.value for item in Split)}"
        ) from None
    if int(max_steps) <= 0:
        raise DataError(f"max_steps must be positive, got {max_steps}")
    if int(preview_size) <= 0:
        raise DataError(f"preview_size must be positive, got {preview_size}")
    policy_names = _resolve_policies(policies)
    checkpoint_specs: list[tuple[str | None, str]] = []
    for item in checkpoints or []:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            checkpoint_specs.append((str(item[0]), str(item[1])))
        else:
            checkpoint_specs.append((None, str(item)))
    checkpoint_paths = [path for _label, path in checkpoint_specs]

    output_path = Path(output)
    ensure_output_outside_git(output_path)

    samples = load_prepared_samples(manifest, prepared, split_value)
    if not samples:
        raise DataError(
            f"split {split_value.value!r} has no samples in {prepared}; "
            "nothing to validate"
        )
    for sample in samples:
        if not hasattr(sample, "reference") or not bool(getattr(sample, "frozen", False)):
            raise DataError(
                "consistency validation requires frozen paired samples with clean "
                f"reference pages; sample {sample.id!r} is not a frozen paired page"
            )

    candidate_specs: list[tuple[str, object]] = [("original", None)]
    for action in ACTION_CANDIDATES:
        candidate_specs.append((f"action:{action.label}", action))
    for name in policy_names:
        try:
            policy = make_baseline_policy(name, seed=seed)
        except ValueError as exc:
            raise DataError(str(exc)) from exc
        candidate_specs.append((f"policy:{name}", policy))
    used_names = {name for name, _ in candidate_specs}
    for index, (label, path) in enumerate(checkpoint_specs):
        loaded = load_checkpoint_policy(path)
        stem = label or Path(path).stem or f"checkpoint-{index}"
        name = f"checkpoint:{stem}"
        if name in used_names:
            name = f"checkpoint:{stem}-{index}"
        used_names.add(name)
        candidate_specs.append((name, loaded.policy))

    try:
        env = PyxisEnv(
            samples=samples,
            mode="inference",
            max_steps=int(max_steps),
            preview_size=int(preview_size),
            reward_mode="unpaired",
        )
    except ValueError as exc:
        raise DataError(str(exc)) from exc

    paired_reward = PairedTerminalReward(PairedPageErrorMetric(), step_cost=0.0)
    unpaired_reward = UnpairedTerminalReward(
        UnpairedDegradationEstimator(), step_cost=0.0
    )

    pages: list[dict] = []
    all_failures: list[dict] = []
    for page_index, sample in enumerate(samples):
        candidates: list[dict] = []
        for name, spec in candidate_specs:
            if name == "original":
                result = _original_candidate(sample)
            elif isinstance(spec, RestorationAction):
                result = _action_candidate(env, spec, page_index)
            else:
                result = _rollout_policy(env, spec, page_index)
            candidates.append(
                _score_candidate(
                    sample=sample,
                    candidate_name=name,
                    result=result,
                    paired_reward=paired_reward,
                    unpaired_reward=unpaired_reward,
                )
            )
        page, failures, _stats = _page_analysis(sample, candidates)
        pages.append(page)
        all_failures.extend(failures)

    observations = [item for page in pages for item in page["candidates"]]
    paired_values = [item["paired_quality_gain"] for item in observations]
    unpaired_values = [item["unpaired_quality_gain"] for item in observations]
    overall_spearman = _spearman(paired_values, unpaired_values)
    overall_kendall = _kendall(paired_values, unpaired_values)

    direction_count = sum(page["direction_disagreement_count"] for page in pages)
    proxy_positive_truth_negative = sum(
        page["proxy_positive_truth_negative_count"] for page in pages
    )
    top1_count = sum(1 for page in pages if page["top1_disagreement"])
    inversion_count = sum(page["rank_inversion_count"] for page in pages)

    if len(pages) < 2 or overall_spearman is None:
        verdict = "insufficient_data"
    elif (
        overall_spearman < float(min_spearman)
        or proxy_positive_truth_negative > 0
    ):
        verdict = "inconsistent"
    else:
        verdict = "consistent"

    page_spearmans = [
        page["spearman_rank_correlation"]
        for page in pages
        if page["spearman_rank_correlation"] is not None
    ]
    summary = {
        "num_pages": len(pages),
        "num_groups": len({page["group"] for page in pages}),
        "num_candidates_per_page": len(candidate_specs),
        "num_observations": len(observations),
        "spearman_rank_correlation": overall_spearman,
        "kendall_tau": overall_kendall,
        "mean_per_page_spearman": (
            float(np.mean(page_spearmans)) if page_spearmans else None
        ),
        "mean_abs_difference": (
            float(
                np.mean(
                    np.abs(
                        np.asarray(paired_values) - np.asarray(unpaired_values)
                    )
                )
            )
            if observations
            else None
        ),
        "direction_disagreement_count": int(direction_count),
        "direction_disagreement_ratio": (
            float(direction_count / len(observations)) if observations else 0.0
        ),
        "proxy_positive_truth_negative_count": int(proxy_positive_truth_negative),
        "top1_disagreement_count": int(top1_count),
        "rank_inversion_count": int(inversion_count),
        "verdict": verdict,
        "paired_metric_role": PAIRED_METRIC_ROLE,
        "unpaired_metric_role": UNPAIRED_METRIC_ROLE,
        "quality_claim": QUALITY_CLAIM,
        "note": PROXY_NOTE,
        "warning": INCONSISTENT_WARNING if verdict == "inconsistent" else None,
    }

    groups = []
    for group_name in sorted({page["group"] for page in pages}):
        group_pages = [page for page in pages if page["group"] == group_name]
        groups.append(_group_summary(group_name, group_pages, all_failures))

    # Failure cases: direction disagreements first, then top-1, then the
    # largest paired-difference rank inversions. Cap the list for readability.
    direction_failures = [
        f for f in all_failures if f["type"] == "direction_disagreement"
    ]
    top1_failures = [f for f in all_failures if f["type"] == "top1_disagreement"]
    inversion_failures = sorted(
        (f for f in all_failures if f["type"] == "rank_inversion"),
        key=lambda f: float(f.get("paired_difference", 0.0)),
        reverse=True,
    )
    failure_cases = (direction_failures + top1_failures + inversion_failures)[:50]

    report = {
        "version": 1,
        "config": {
            "manifest": str(manifest),
            "prepared": str(prepared),
            "split": split_value.value,
            "policies": list(policy_names),
            "checkpoints": checkpoint_paths,
            "max_steps": int(max_steps),
            "preview_size": int(preview_size),
            "seed": int(seed),
            "min_spearman": float(min_spearman),
        },
        "metric_definitions": {
            "paired_quality_gain": (
                "ground-truth restoration quality: paired page error of the "
                "original page minus the final page against the clean reference "
                "(higher is better)"
            ),
            "unpaired_quality_gain": (
                "proxy restoration quality: estimated remaining degradation of "
                "the original page minus the final page without a clean reference "
                "(higher is better); not ground truth"
            ),
        },
        "summary": summary,
        "groups": groups,
        "candidates": [name for name, _ in candidate_specs],
        "failure_cases": failure_cases,
        "per_page": pages,
        "notes": [
            PROXY_NOTE,
            "Consistency metrics use quality gain before step cost so that "
            "ranking reflects restoration quality rather than trajectory length.",
            "Only frozen paired pages from the test split are accepted; pages "
            "used for training are rejected.",
        ],
    }
    _write_text(
        output_path / "report.json",
        json.dumps(report, indent=2, sort_keys=True) + "\n",
    )
    _write_text(output_path / "report.md", _render_markdown(report))
    return report
