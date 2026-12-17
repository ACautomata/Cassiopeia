"""Shared data types for the style checker."""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class Rule(Enum):
    """The four mechanical style rules checked by the command."""

    R1 = "R1"
    R2 = "R2"
    R4 = "R4"
    R6 = "R6"


class Scope(Enum):
    """How strictly the rules apply to a source file."""

    STRICT = "strict"
    TESTS = "tests"


class CheckerError(Exception):
    """Raised when the checker cannot complete a scan."""


@dataclass(frozen=True)
class Violation:
    """One reported rule violation."""

    path: Path
    line: int
    rule: Rule
    message: str
    column: int = 0

    def render(self, base: Path) -> str:
        resolved = self.path.resolve()
        try:
            display = str(resolved.relative_to(base.resolve()))
        except ValueError:
            display = str(resolved)
        return f"{display}:{self.line}: {self.rule.value} {self.message}"


class ViolationDeduplicator:
    """Keep the first occurrence of each violation identified by a key."""

    def __init__(self, key: Callable[[Violation], object]) -> None:
        self._key = key

    def deduplicate(self, violations: list[Violation]) -> list[Violation]:
        seen: set[object] = set()
        unique: list[Violation] = []
        for violation in violations:
            identity = self._key(violation)
            if identity in seen:
                continue
            seen.add(identity)
            unique.append(violation)
        return unique


@dataclass(frozen=True)
class SourceFile:
    """A parsed Python file together with its AST parent links."""

    path: Path
    scope: Scope
    source: str
    tree: ast.Module
    parents: dict[ast.AST, ast.AST] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path, scope: Scope) -> "SourceFile":
        try:
            source = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise CheckerError(f"cannot read {path}: {exc}") from exc
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            raise CheckerError(f"cannot parse {path}:{exc.lineno}: {exc.msg}") from exc
        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent
        return cls(path=path, scope=scope, source=source, tree=tree, parents=parents)

    def ancestors(self, node: ast.AST) -> list[ast.AST]:
        chain: list[ast.AST] = []
        current = self.parents.get(node)
        while current is not None:
            chain.append(current)
            current = self.parents.get(current)
        return chain
