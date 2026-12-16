"""Orchestration of scanning and rule evaluation."""

from __future__ import annotations

from pathlib import Path

from cassiopeia.stylecheck.model import Violation, ViolationDeduplicator
from cassiopeia.stylecheck.rules import (
    ClassRoleRule,
    FreeFunctionRule,
    ImportRule,
    InheritanceRule,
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
            ClassRoleRule(),
            self.import_rule,
        ]
        self.deduplicator = ViolationDeduplicator(
            lambda violation: (
                violation.path.resolve(),
                violation.line,
                violation.column,
                violation.rule.value,
                violation.message,
            )
        )

    def resolve_targets(self, raw_paths: list[str]) -> list[Path]:
        return self.scanner.resolve_targets(raw_paths)

    def check(self, targets: list[Path]) -> list[Violation]:
        sources = self.scanner.collect(targets)
        violations: list[Violation] = []
        for source in sources:
            for rule in self.rules:
                violations.extend(rule.check(source))
        violations.extend(self.import_rule.check_with_ruff(sources))
        unique = self.deduplicator.deduplicate(violations)
        unique.sort(
            key=lambda item: (
                str(item.path),
                item.line,
                item.column,
                item.rule.value,
            )
        )
        return unique
