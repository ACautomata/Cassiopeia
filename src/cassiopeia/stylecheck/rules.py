"""AST and ruff-based implementations of the four style rules."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
from pathlib import Path
from typing import Protocol

from cassiopeia.stylecheck.model import CheckerError, Rule, Scope, SourceFile, Violation

EXEMPT_BASE_NAMES = frozenset(
    {
        "object",
        "ABC",
        "Protocol",
        "Exception",
        "BaseException",
        "NamedTuple",
        "Enum",
        "IntEnum",
        "StrEnum",
        "Flag",
        "IntFlag",
        "TypedDict",
        "Generic",
        "ValueError",
        "TypeError",
        "RuntimeError",
        "KeyError",
        "IndexError",
        "OSError",
        "ImportError",
        "LookupError",
        "ArithmeticError",
        "AssertionError",
        "AttributeError",
        "NotImplementedError",
        "StopIteration",
        "FileNotFoundError",
        "PermissionError",
        "TimeoutError",
        "ConnectionError",
        "UnicodeError",
        "ZeroDivisionError",
    }
)
INTERFACE_BASE_NAMES = frozenset({"ABC", "Protocol"})
EXCEPTION_BASE_NAMES = frozenset(
    name
    for name in EXEMPT_BASE_NAMES
    if name.endswith("Error") or name.endswith("Exception")
)


class StyleRule(Protocol):
    """A rule that inspects one parsed source file."""

    def check(self, source: SourceFile) -> list[Violation]: ...


class FreeFunctionRule:
    """R1: no module-level def except main and main-guard glue."""

    def check(self, source: SourceFile) -> list[Violation]:
        if source.scope is Scope.TESTS:
            return []
        violations: list[Violation] = []
        for node in ast.walk(source.tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            ancestors = source.ancestors(node)
            if any(
                isinstance(
                    parent,
                    (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda),
                )
                for parent in ancestors
            ):
                continue
            if node.name == "main":
                continue
            if any(
                isinstance(parent, ast.If) and self._is_main_guard(parent.test)
                for parent in ancestors
            ):
                continue
            violations.append(
                Violation(
                    path=source.path,
                    line=node.lineno,
                    rule=Rule.R1,
                    message=f"module-level function '{node.name}' (only main is allowed)",
                )
            )
        return violations

    def _is_main_guard(self, test: ast.AST) -> bool:
        if not isinstance(test, ast.Compare):
            return False
        if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
            return False
        left = test.left
        right = test.comparators[0]
        return (self._is_name(left) and self._is_main_constant(right)) or (
            self._is_main_constant(left) and self._is_name(right)
        )

    def _is_name(self, node: ast.AST) -> bool:
        return isinstance(node, ast.Name) and node.id == "__name__"

    def _is_main_constant(self, node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and node.value == "__main__"


class InheritanceRule:
    """R2: no implementation inheritance; interfaces and exceptions are exempt."""

    def check(self, source: SourceFile) -> list[Violation]:
        classes = [
            node for node in ast.walk(source.tree) if isinstance(node, ast.ClassDef)
        ]
        interface_names = self._collect_interface_names(classes)
        exception_names = self._collect_exception_names(classes)
        violations: list[Violation] = []
        for node in classes:
            if self._is_dataclass(node):
                continue
            for base in node.bases:
                if self._is_exempt_base(base, interface_names, exception_names):
                    continue
                violations.append(
                    Violation(
                        path=source.path,
                        line=node.lineno,
                        rule=Rule.R2,
                        message=(
                            f"class '{node.name}' inherits from '{ast.unparse(base)}' "
                            "(use composition or an interface)"
                        ),
                    )
                )
        return violations

    def _collect_interface_names(self, classes: list[ast.ClassDef]) -> set[str]:
        names: set[str] = set()
        changed = True
        while changed:
            changed = False
            for node in classes:
                if node.name in names:
                    continue
                if any(self._is_interface_base(base, names) for base in node.bases):
                    names.add(node.name)
                    changed = True
        return names

    def _is_interface_base(self, base: ast.AST, names: set[str]) -> bool:
        unwrapped = self._unwrap(base)
        if isinstance(unwrapped, ast.Name):
            return unwrapped.id in INTERFACE_BASE_NAMES or unwrapped.id in names
        if isinstance(unwrapped, ast.Attribute):
            return unwrapped.attr in INTERFACE_BASE_NAMES
        return False

    def _collect_exception_names(self, classes: list[ast.ClassDef]) -> set[str]:
        names: set[str] = set()
        changed = True
        while changed:
            changed = False
            for node in classes:
                if node.name in names:
                    continue
                if any(self._is_exception_base(base, names) for base in node.bases):
                    names.add(node.name)
                    changed = True
        return names

    def _is_exception_base(self, base: ast.AST, names: set[str]) -> bool:
        unwrapped = self._unwrap(base)
        if isinstance(unwrapped, ast.Name):
            name = unwrapped.id
            return (
                name in EXCEPTION_BASE_NAMES
                or name in names
                or name.endswith("Error")
                or name.endswith("Exception")
            )
        if isinstance(unwrapped, ast.Attribute):
            return unwrapped.attr.endswith("Error") or unwrapped.attr.endswith(
                "Exception"
            )
        return False

    def _is_exempt_base(
        self,
        base: ast.AST,
        interface_names: set[str],
        exception_names: set[str],
    ) -> bool:
        unwrapped = self._unwrap(base)
        if isinstance(unwrapped, ast.Name):
            name = unwrapped.id
            if name in EXEMPT_BASE_NAMES:
                return True
            if name in interface_names or name in exception_names:
                return True
            return name.endswith("Error") or name.endswith("Exception")
        if isinstance(unwrapped, ast.Attribute):
            root = self._root_name(unwrapped)
            if root == "cassiopeia":
                return False
            return True
        return False

    def _unwrap(self, base: ast.AST) -> ast.AST:
        while isinstance(base, ast.Subscript):
            base = base.value
        return base

    def _root_name(self, node: ast.AST) -> str | None:
        current = node
        while isinstance(current, ast.Attribute):
            current = current.value
        if isinstance(current, ast.Name):
            return current.id
        return None

    def _is_dataclass(self, node: ast.ClassDef) -> bool:
        for decorator in node.decorator_list:
            target = decorator.func if isinstance(decorator, ast.Call) else decorator
            if isinstance(target, ast.Name) and target.id == "dataclass":
                return True
            if isinstance(target, ast.Attribute) and target.attr == "dataclass":
                return True
        return False


class PrivateClassRule:
    """R4: no classes whose names start with an underscore."""

    def check(self, source: SourceFile) -> list[Violation]:
        violations: list[Violation] = []
        for node in ast.walk(source.tree):
            if isinstance(node, ast.ClassDef) and node.name.startswith("_"):
                violations.append(
                    Violation(
                        path=source.path,
                        line=node.lineno,
                        rule=Rule.R4,
                        message=f"private class '{node.name}'",
                    )
                )
        return violations


class ImportRule:
    """R6: imports at the top of the file, absolute, and not wrapped in try/except."""

    def __init__(self, ruff_executable: str | None = None) -> None:
        self.ruff_executable = (
            ruff_executable if ruff_executable is not None else shutil.which("ruff")
        )

    def check(self, source: SourceFile) -> list[Violation]:
        violations: list[Violation] = []
        module_imports = {
            id(stmt)
            for stmt in source.tree.body
            if isinstance(stmt, (ast.Import, ast.ImportFrom))
        }
        seen_code = False
        for index, stmt in enumerate(source.tree.body):
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                if isinstance(stmt, ast.ImportFrom) and stmt.level > 0:
                    violations.append(
                        self._violation(
                            source, stmt, "relative import; use absolute imports"
                        )
                    )
                if seen_code:
                    violations.append(
                        self._violation(
                            source, stmt, "module-level import not at top of file"
                        )
                    )
            elif index == 0 and self._is_docstring(stmt):
                continue
            else:
                seen_code = True
        for node in ast.walk(source.tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if id(node) in module_imports:
                continue
            ancestors = source.ancestors(node)
            if any(isinstance(parent, (ast.Try, ast.TryStar)) for parent in ancestors):
                violations.append(
                    self._violation(source, node, "import wrapped in try/except")
                )
            else:
                violations.append(
                    self._violation(source, node, "import not at top of file")
                )
        return self._deduplicate(violations)

    def check_with_ruff(self, sources: list[SourceFile]) -> list[Violation]:
        if not self.ruff_executable or not sources:
            return []
        command = [
            self.ruff_executable,
            "check",
            "--isolated",
            "--no-cache",
            "--no-respect-gitignore",
            "--select",
            "E402,TID252",
            "--config",
            'lint.flake8-tidy-imports.ban-relative-imports = "all"',
            "--output-format",
            "json",
            *[str(source.path) for source in sources],
        ]
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=120
        )
        if completed.returncode not in (0, 1):
            raise CheckerError(
                f"ruff failed with exit code {completed.returncode}: "
                f"{completed.stderr.strip()}"
            )
        try:
            diagnostics = json.loads(completed.stdout or "[]")
        except json.JSONDecodeError as exc:
            raise CheckerError(f"cannot parse ruff output: {exc}") from exc
        by_path = {source.path.resolve(): source for source in sources}
        violations: list[Violation] = []
        for diagnostic in diagnostics:
            code = diagnostic.get("code")
            if code not in {"E402", "TID252"}:
                continue
            path = Path(diagnostic["filename"]).resolve()
            source = by_path.get(path)
            if source is None:
                continue
            line = diagnostic.get("location", {}).get("row", 1)
            message = diagnostic.get("message", code)
            violations.append(
                Violation(
                    path=source.path,
                    line=line,
                    rule=Rule.R6,
                    message=f"ruff {code}: {message}",
                )
            )
        return violations

    def _is_docstring(self, stmt: ast.stmt) -> bool:
        return (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )

    def _violation(self, source: SourceFile, node: ast.AST, message: str) -> Violation:
        return Violation(
            path=source.path,
            line=getattr(node, "lineno", 1),
            rule=Rule.R6,
            message=message,
        )

    def _deduplicate(self, violations: list[Violation]) -> list[Violation]:
        seen: set[tuple[int, str]] = set()
        unique: list[Violation] = []
        for violation in violations:
            key = (violation.line, violation.message)
            if key in seen:
                continue
            seen.add(key)
            unique.append(violation)
        return unique
