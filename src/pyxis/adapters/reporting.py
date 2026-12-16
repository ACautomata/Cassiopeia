"""Outer report formatting helpers shared by evaluation and consistency reports."""

from __future__ import annotations


class ReportValueFormatter:
    """Format optional numeric/list values for Markdown report tables."""

    def format(self, value) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)

    def format_values(self, value) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, dict):
            return ", ".join(
                f"{key}={self.format(val)}" for key, val in value.items()
            )
        if isinstance(value, (list, tuple)):
            return ", ".join(self.format(item) for item in value)
        return self.format(value)
