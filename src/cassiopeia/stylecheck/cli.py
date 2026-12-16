"""Command-line entry point for the Cassiopeia style checker.

Usage:
    python -m cassiopeia.stylecheck [PATH ...]

With no paths the command scans ``src/cassiopeia`` and ``tests`` under the
current repository root. R6 uses ruff (E402, TID252) when the ``ruff``
executable is on PATH and falls back to AST checks otherwise.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cassiopeia.stylecheck.checker import StyleChecker
from cassiopeia.stylecheck.model import Violation


class StyleReport:
    """Render violations and compute the command exit code."""

    def __init__(self, violations: list[Violation], base: Path) -> None:
        self.violations = violations
        self.base = base

    def render(self) -> str:
        return "\n".join(
            violation.render(self.base) for violation in self.violations
        )

    def exit_code(self) -> int:
        return 1 if self.violations else 0


class StyleCheckCommand:
    """Parse arguments and run the style checker."""

    def run(self, argv: list[str] | None = None) -> int:
        parser = argparse.ArgumentParser(
            prog="python -m cassiopeia.stylecheck",
            description="Check Cassiopeia Python style rules R1, R2, R4 and R6.",
        )
        parser.add_argument(
            "paths",
            nargs="*",
            help="Files or directories to check (default: repository root).",
        )
        args = parser.parse_args(argv)
        checker = StyleChecker()
        targets = checker.resolve_targets(args.paths)
        violations = checker.check(targets)
        report = StyleReport(violations, Path.cwd())
        output = report.render()
        if output:
            print(output)
        return report.exit_code()


def main(argv: list[str] | None = None) -> int:
    try:
        return StyleCheckCommand().run(argv)
    except SystemExit:
        raise
    except Exception as exc:
        print(f"stylecheck: error: {exc}", file=sys.stderr)
        return 2
