"""Markdown renderer for paired/unpaired consistency reports."""

from __future__ import annotations

from pyxis.adapters.reporting import ReportValueFormatter


class ConsistencyMarkdownRenderer:
    """Render a consistency report dict as Markdown."""

    def __init__(self):
        self.formatter = ReportValueFormatter()

    def render(self, report: dict) -> str:
        fmt = self.formatter.format
        fmt_values = self.formatter.format_values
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
                f"{fmt(summary['spearman_rank_correlation'])}",
                f"- kendall tau: {fmt(summary['kendall_tau'])}",
                f"- mean per-page spearman: "
                f"{fmt(summary['mean_per_page_spearman'])}",
                f"- excluded unchanged candidates: "
                f"{summary['excluded_unchanged_candidates']}",
                f"- mean absolute difference: {fmt(summary['mean_abs_difference'])}",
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
                f"{fmt(group['spearman_rank_correlation'])} | "
                f"{fmt(group['kendall_tau'])} | "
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
                f"{fmt_values(paired)} | {fmt_values(unpaired)} |"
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
                    f"{fmt(item['paired_quality_gain'])} | "
                    f"{fmt(item['unpaired_quality_gain'])} |"
                )
        lines.append("")
        return "\n".join(lines)
