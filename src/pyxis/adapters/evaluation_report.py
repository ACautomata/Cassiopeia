"""Markdown renderer for Pyxis evaluation reports."""

from __future__ import annotations

from pyxis.adapters.reporting import ReportValueFormatter


class EvaluationMarkdownRenderer:
    """Render an evaluation report dict as Markdown."""

    def __init__(self):
        self.formatter = ReportValueFormatter()

    def render(self, report: dict) -> str:
        fmt = self.formatter.format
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
                    f"- terminal reward mean: {fmt(policy['terminal_reward']['mean'])}",
                    f"- terminal reward std: {fmt(policy['terminal_reward']['std'])}",
                    f"- steps mean: {fmt(policy['steps']['mean'])}",
                    f"- steps min/max: {fmt(policy['steps']['min'])} / "
                    f"{fmt(policy['steps']['max'])}",
                    f"- not_applicable ratio: {fmt(policy['not_applicable_ratio'])}",
                    "",
                    "### Terminal reward components (mean)",
                    "",
                    "| component | mean | min | max | direction |",
                    "| --- | --- | --- | --- | --- |",
                ]
            )
            for name, stats in policy["reward_components"].items():
                lines.append(
                    f"| {name} | {fmt(stats['mean'])} | "
                    f"{fmt(stats['min'])} | {fmt(stats['max'])} | "
                    f"{report['component_directions'].get(name, report['component_directions']['default'])} |"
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
                lines.append(f"| {name} | {fmt(value)} |")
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
                    f"{fmt(consistency.get('spearman_rank_correlation'))}",
                    f"- mean absolute difference: "
                    f"{fmt(consistency.get('mean_abs_difference'))}",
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
                    f"{fmt(page['terminal_reward'])} | "
                    f"{', '.join(page['actions'])} |"
                )
            lines.append("")
        if report.get("notes"):
            lines.extend(["## Notes", ""])
            for note in report["notes"]:
                lines.append(f"- {note}")
            lines.append("")
        return "\n".join(lines)
