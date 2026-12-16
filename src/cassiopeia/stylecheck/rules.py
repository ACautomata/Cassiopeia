"""AST and ruff-based implementations of the four style rules."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
from pathlib import Path
from typing import Protocol

from cassiopeia.stylecheck.model import (
    CheckerError,
    Rule,
    Scope,
    SourceFile,
    Violation,
    ViolationDeduplicator,
)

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
UTILITY_CLASS_SUFFIXES = (
    "Helper",
    "Helpers",
    "Util",
    "Utils",
    "Utility",
    "Utilities",
    "Common",
    "Commons",
    "Misc",
    "Miscellaneous",
    "Tool",
    "Tools",
)


class StyleRule(Protocol):
    """A rule that inspects one parsed source file."""

    def check(self, source: SourceFile) -> list[Violation]: ...


class BaseExpression:
    """Normalize a class base expression by peeling generic subscripts."""

    def unwrap(self, base: ast.AST) -> ast.AST:
        while isinstance(base, ast.Subscript):
            base = base.value
        return base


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
                    column=node.col_offset + 1,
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


class ImportedBaseResolver:
    """Resolve imported base classes to decide whether they are interfaces or exceptions."""

    def __init__(self) -> None:
        self._trees: dict[Path, ast.Module | None] = {}
        self._kinds: dict[tuple[Path, str], str | None] = {}
        self._visiting: set[tuple[Path, str]] = set()
        self._expressions = BaseExpression()

    def base_status(self, source: SourceFile, base: ast.AST) -> str | None:
        """Return 'interface', 'exception', 'local', or None when unresolved."""
        unwrapped = self._expressions.unwrap(base)
        if isinstance(unwrapped, ast.Name):
            return self._name_status(source.path, source.tree, unwrapped.id)
        if isinstance(unwrapped, ast.Attribute):
            return self._attribute_status(source.path, source.tree, unwrapped)
        return None

    def _name_status(self, path: Path, tree: ast.Module, name: str) -> str | None:
        target = self._imported_symbols(path, tree).get(name)
        if target is not None:
            kind = self._class_kind(target[0], target[1])
            return kind if kind is not None else "local"
        if self._find_class(tree, name) is not None:
            kind = self._class_kind(path, name)
            return kind if kind is not None else "local"
        return None

    def _attribute_status(self, path: Path, tree: ast.Module, node: ast.AST) -> str | None:
        parts = self._split_attribute(node)
        if parts is None:
            return None
        module_name, class_name = parts
        module_path = self._resolve_module(path, tree, module_name)
        if module_path is None:
            return None
        kind = self._class_kind(module_path, class_name)
        return kind if kind is not None else "local"

    def _class_kind(self, module_path: Path, class_name: str) -> str | None:
        key = (module_path, class_name)
        if key in self._kinds:
            return self._kinds[key]
        if key in self._visiting:
            return None
        tree = self._tree(module_path)
        if tree is None:
            self._kinds[key] = None
            return None
        node = self._find_class(tree, class_name)
        if node is None:
            self._visiting.add(key)
            reexport = self._imported_symbols(module_path, tree).get(class_name)
            kind = (
                self._class_kind(reexport[0], reexport[1])
                if reexport is not None
                else None
            )
            self._visiting.discard(key)
            self._kinds[key] = kind
            return kind
        self._visiting.add(key)
        kind: str | None = None
        for base in node.bases:
            base_kind = self._base_kind(module_path, tree, base)
            if base_kind == "exception":
                kind = "exception"
                break
            if base_kind == "interface":
                kind = "interface"
        self._visiting.discard(key)
        self._kinds[key] = kind
        return kind

    def _base_kind(self, path: Path, tree: ast.Module, base: ast.AST) -> str | None:
        unwrapped = self._expressions.unwrap(base)
        if isinstance(unwrapped, ast.Name):
            name = unwrapped.id
            if name in INTERFACE_BASE_NAMES:
                return "interface"
            if name in EXCEPTION_BASE_NAMES:
                return "exception"
            target = self._imported_symbols(path, tree).get(name)
            if target is not None:
                return self._class_kind(target[0], target[1])
            if self._find_class(tree, name) is not None:
                return self._class_kind(path, name)
            if name.endswith(("Error", "Exception")):
                return "exception"
            return None
        if isinstance(unwrapped, ast.Attribute):
            return self._attribute_kind(path, tree, unwrapped)
        return None

    def _attribute_kind(self, path: Path, tree: ast.Module, node: ast.AST) -> str | None:
        parts = self._split_attribute(node)
        if parts is None:
            return None
        module_name, class_name = parts
        module_path = self._resolve_module(path, tree, module_name)
        if module_path is None:
            return None
        return self._class_kind(module_path, class_name)

    def _split_attribute(self, node: ast.AST) -> tuple[str, str] | None:
        dotted = self._dotted_name(node)
        if dotted is None:
            return None
        module_name, _, class_name = dotted.rpartition(".")
        if not module_name:
            return None
        return module_name, class_name

    def _resolve_module(self, path: Path, tree: ast.Module, module_name: str) -> Path | None:
        module_path = self._module_aliases(path, tree).get(module_name)
        if module_path is not None:
            return module_path
        if module_name.split(".")[0] == "cassiopeia":
            return self._module_path(path, module_name, 0)
        return None

    def _imported_symbols(
        self, path: Path, tree: ast.Module
    ) -> dict[str, tuple[Path, str]]:
        symbols: dict[str, tuple[Path, str]] = {}
        for stmt in tree.body:
            if not isinstance(stmt, ast.ImportFrom) or not stmt.module:
                continue
            module_path = self._module_path(path, stmt.module, stmt.level)
            if module_path is None:
                continue
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                symbols[local] = (module_path, alias.name)
        return symbols

    def _module_aliases(self, path: Path, tree: ast.Module) -> dict[str, Path]:
        aliases: dict[str, Path] = {}
        for stmt in tree.body:
            if not isinstance(stmt, ast.Import):
                continue
            for alias in stmt.names:
                module_path = self._module_path(path, alias.name, 0)
                if module_path is None:
                    continue
                if alias.asname:
                    aliases[alias.asname] = module_path
                else:
                    aliases[alias.name] = module_path
                    root = alias.name.split(".")[0]
                    root_path = self._module_path(path, root, 0)
                    if root_path is not None:
                        aliases.setdefault(root, root_path)
        return aliases

    def _module_path(self, source_path: Path, module_name: str, level: int) -> Path | None:
        src_dir = self._source_root(source_path)
        if src_dir is None:
            return None
        if level > 0:
            try:
                relative = source_path.resolve().relative_to(src_dir.resolve())
            except ValueError:
                return None
            package_parts = list(relative.with_suffix("").parts[:-1])
            keep = len(package_parts) - (level - 1)
            if keep < 0:
                return None
            parts = package_parts[:keep] + module_name.split(".")
        else:
            parts = module_name.split(".")
        resolved = self._module_file(src_dir.joinpath(*parts))
        if resolved is not None:
            return resolved
        if level == 0:
            return self._module_file(src_dir / "cassiopeia" / Path(*parts))
        return None

    def _module_file(self, candidate: Path) -> Path | None:
        if candidate.with_suffix(".py").is_file():
            return candidate.with_suffix(".py")
        if (candidate / "__init__.py").is_file():
            return candidate / "__init__.py"
        return None

    def _source_root(self, source_path: Path) -> Path | None:
        for parent in source_path.resolve().parents:
            if parent.name == "src" and (parent / "cassiopeia").is_dir():
                return parent
            if (parent / "src" / "cassiopeia").is_dir():
                return parent / "src"
        return None

    def _tree(self, path: Path) -> ast.Module | None:
        if path not in self._trees:
            try:
                self._trees[path] = ast.parse(
                    path.read_text(encoding="utf-8"), filename=str(path)
                )
            except (OSError, SyntaxError):
                self._trees[path] = None
        return self._trees[path]

    def _find_class(self, tree: ast.Module, class_name: str) -> ast.ClassDef | None:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                return node
        return None

    def _dotted_name(self, node: ast.AST) -> str | None:
        parts: list[str] = []
        current = node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if not isinstance(current, ast.Name):
            return None
        parts.append(current.id)
        return ".".join(reversed(parts))


class InheritanceRule:
    """R2: no implementation inheritance; interfaces and exceptions are exempt."""

    def __init__(self, resolver: ImportedBaseResolver | None = None) -> None:
        self.resolver = resolver if resolver is not None else ImportedBaseResolver()
        self._expressions = BaseExpression()

    def check(self, source: SourceFile) -> list[Violation]:
        classes = [
            node for node in ast.walk(source.tree) if isinstance(node, ast.ClassDef)
        ]
        interface_names = self._collect_interface_names(classes)
        exception_names = self._collect_exception_names(source, classes)
        violations: list[Violation] = []
        for node in classes:
            for base in node.bases:
                if self._is_exempt_base(
                    source, base, interface_names, exception_names
                ):
                    continue
                if self.resolver.base_status(source, base) in {
                    "interface",
                    "exception",
                }:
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
                        column=node.col_offset + 1,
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
        unwrapped = self._expressions.unwrap(base)
        if isinstance(unwrapped, ast.Name):
            return unwrapped.id in INTERFACE_BASE_NAMES or unwrapped.id in names
        if isinstance(unwrapped, ast.Attribute):
            return unwrapped.attr in INTERFACE_BASE_NAMES
        return False

    def _collect_exception_names(
        self, source: SourceFile, classes: list[ast.ClassDef]
    ) -> set[str]:
        names: set[str] = set()
        changed = True
        while changed:
            changed = False
            for node in classes:
                if node.name in names:
                    continue
                if any(
                    self._is_exception_base(source, base, names)
                    for base in node.bases
                ):
                    names.add(node.name)
                    changed = True
        return names

    def _is_exception_base(
        self, source: SourceFile, base: ast.AST, names: set[str]
    ) -> bool:
        unwrapped = self._expressions.unwrap(base)
        if isinstance(unwrapped, ast.Name):
            name = unwrapped.id
            if name in EXCEPTION_BASE_NAMES or name in names:
                return True
            status = self.resolver.base_status(source, base)
            if status == "exception":
                return True
            if status in {"interface", "local"}:
                return False
            return name.endswith(("Error", "Exception"))
        if isinstance(unwrapped, ast.Attribute):
            status = self.resolver.base_status(source, base)
            if status is not None:
                return status == "exception"
            return unwrapped.attr.endswith(("Error", "Exception"))
        return False

    def _is_exempt_base(
        self,
        source: SourceFile,
        base: ast.AST,
        interface_names: set[str],
        exception_names: set[str],
    ) -> bool:
        unwrapped = self._expressions.unwrap(base)
        if isinstance(unwrapped, ast.Name):
            name = unwrapped.id
            if name in EXEMPT_BASE_NAMES:
                return True
            if name in interface_names or name in exception_names:
                return True
            if name.endswith(("Error", "Exception")):
                return self.resolver.base_status(source, base) != "local"
            return False
        if isinstance(unwrapped, ast.Attribute):
            return self.resolver.base_status(source, base) is None
        return False


class ClassRoleRule:
    """R4: no private, generic utility, or nested classes."""

    def check(self, source: SourceFile) -> list[Violation]:
        violations: list[Violation] = []
        for node in ast.walk(source.tree):
            if not isinstance(node, ast.ClassDef):
                continue
            message = self._violation_message(source, node)
            if message is None:
                continue
            violations.append(
                Violation(
                    path=source.path,
                    line=node.lineno,
                    rule=Rule.R4,
                    message=message,
                    column=node.col_offset + 1,
                )
            )
        return violations

    def _violation_message(self, source: SourceFile, node: ast.ClassDef) -> str | None:
        if node.name.startswith("_"):
            return f"private class '{node.name}'"
        if node.name.endswith(UTILITY_CLASS_SUFFIXES):
            return f"generic utility class '{node.name}'"
        if any(
            isinstance(parent, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            for parent in source.ancestors(node)
        ):
            return f"nested class '{node.name}'"
        return None


class ImportRule:
    """R6: imports at the top of the file, absolute, and not wrapped in try/except."""

    def __init__(self, ruff_executable: str | None = None) -> None:
        self.ruff_executable = (
            ruff_executable if ruff_executable is not None else shutil.which("ruff")
        )
        self._deduplicator = ViolationDeduplicator(
            lambda violation: (violation.line, violation.column, violation.message)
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
                if (
                    isinstance(stmt, ast.ImportFrom)
                    and stmt.level > 0
                    and not self.ruff_executable
                ):
                    violations.append(
                        self._violation(
                            source, stmt, "relative import; use absolute imports"
                        )
                    )
                if seen_code and not self.ruff_executable:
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
        return self._deduplicator.deduplicate(violations)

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
            location = diagnostic.get("location", {})
            line = location.get("row", 1)
            column = location.get("column", 0)
            message = diagnostic.get("message", code)
            violations.append(
                Violation(
                    path=source.path,
                    line=line,
                    rule=Rule.R6,
                    message=f"ruff {code}: {message}",
                    column=column,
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
            column=getattr(node, "col_offset", 0) + 1,
        )
