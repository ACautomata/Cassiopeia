"""Orchestration of scanning and rule evaluation."""

from __future__ import annotations

from pathlib import Path

from cassiopeia.stylecheck.model import Violation
from cassiopeia.stylecheck.rules import (
    FreeFunctionRule,
    ImportRule,
    InheritanceRule,
    PrivateClassRule,
    StyleRule,
)
from cassiopeia.stylecheck.scanner import RepositoryScanner


class StyleChecker:
    """Run all style rules over a set of target paths."""

    def __init__(self) -> None:
        self.scanner = RepositoryScanner()
        self.import_rule = ImportRule()
        self.rules: list[StyleRule] = [
            FreeFunctionRule(),
            InheritanceRule(),
            PrivateClassRule(),
            self.import_rule,
        ]

    def resolve_targets(self, raw_paths: list[str]) -> list[Path]:
        return self.scanner.resolve_targets(raw_paths)

    def check(self, targets: list[Path]) -> list[Violation]:
        sources = self.scanner.collect(targets)
        violations: list[Violation] = []
        for source in sources:
            for rule in self.rules:
                violations.extend(rule.check(source))
        violations.extend(self.import_rule.check_with_ruff(sources))
        return self._deduplicate(violations)

    def _deduplicate(self, violations: list[Violation]) -> list[Violation]:
        seen: set[tuple[Path, int, str]] = set()
        unique: list[Violation] = []
        for violation in violations:
            key = (violation.path.resolve(), violation.line, violation.rule.value)
            if key in seen:
                continue
            seen.add(key)
            unique.append(violation)
        unique.sort(key=lambda item: (str(item.path), item.line, item.rule.value))
        return unique
