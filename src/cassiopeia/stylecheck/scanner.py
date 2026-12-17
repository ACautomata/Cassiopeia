"""Resolve command-line paths into source files with their rule scope."""

from __future__ import annotations

from pathlib import Path

from cassiopeia.stylecheck.model import CheckerError, Scope, SourceFile

EXCLUDED_DIRECTORY_NAMES = frozenset(
    {
        "__pycache__",
        ".git",
        ".venv",
        "venv",
        "node_modules",
        ".claude",
        "fixtures",
    }
)


class RepositoryScanner:
    """Collect Python files from explicit targets or the repository root."""

    def resolve_targets(self, raw_paths: list[str]) -> list[Path]:
        if not raw_paths:
            root = Path.cwd()
            targets = self._roots_for_repository(root)
            if not targets:
                raise CheckerError(
                    f"{root} is not a repository root (expected src/cassiopeia or tests)"
                )
            return targets
        targets: list[Path] = []
        for raw in raw_paths:
            path = Path(raw)
            if not path.exists():
                raise CheckerError(f"path does not exist: {path}")
            targets.extend(self._expand_target(path))
        return targets

    def collect(self, targets: list[Path]) -> list[SourceFile]:
        files: list[Path] = []
        for target in targets:
            if target.is_file():
                files.append(target)
            else:
                files.extend(self._walk(target))
        unique = sorted({path.resolve() for path in files})
        return [SourceFile.load(path, self.scope_for(path)) for path in unique]

    def scope_for(self, path: Path) -> Scope:
        if "tests" in path.resolve().parts:
            return Scope.TESTS
        return Scope.STRICT

    def _expand_target(self, path: Path) -> list[Path]:
        if path.is_file():
            return [path]
        repository_roots = self._roots_for_repository(path)
        if repository_roots:
            return repository_roots
        if path.name == "src" and path.is_dir():
            packages = self._source_packages(path)
            if packages:
                return packages
        return [path]

    def _roots_for_repository(self, directory: Path) -> list[Path]:
        roots = self._source_packages(directory / "src")
        tests = directory / "tests"
        if tests.is_dir():
            roots.append(tests)
        return roots

    def _source_packages(self, src_dir: Path) -> list[Path]:
        if not src_dir.is_dir():
            return []
        return [child for child in sorted(src_dir.iterdir()) if child.is_dir()]

    def _walk(self, directory: Path) -> list[Path]:
        found: list[Path] = []
        for child in sorted(directory.iterdir()):
            if child.is_dir():
                if child.name.startswith(".") or child.name in EXCLUDED_DIRECTORY_NAMES:
                    continue
                found.extend(self._walk(child))
            elif child.suffix == ".py":
                found.append(child)
        return found
