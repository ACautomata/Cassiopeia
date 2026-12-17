"""Fixture tests for the style checker command."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "stylecheck"


def _run_stylecheck(*args, cwd=None, env=None):
    run_env = os.environ.copy()
    run_env["PYTHONPATH"] = str(SRC_DIR) + (
        os.pathsep + run_env["PYTHONPATH"] if run_env.get("PYTHONPATH") else ""
    )
    if env is not None:
        run_env.update(env)
    return subprocess.run(
        [sys.executable, "-m", "cassiopeia.stylecheck", *[str(a) for a in args]],
        cwd=str(cwd) if cwd is not None else str(REPO_ROOT),
        env=run_env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _install_fixture(tmp_path, fixture_name, relative_destination):
    destination = tmp_path / relative_destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FIXTURES_DIR / fixture_name, destination)
    return destination


def _display(path, cwd):
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(cwd.resolve()))
    except ValueError:
        return str(resolved)


def _assert_violation(result, path, line, rule, cwd=REPO_ROOT):
    assert result.returncode == 1, result.stdout + result.stderr
    expected = f"{_display(path, cwd)}:{line}: {rule}"
    assert expected in result.stdout, result.stdout


@pytest.mark.parametrize(
    ("fixture_name", "line", "rule"),
    [
        ("violation_r1_free_function.py.fixture", 4, "R1"),
        ("violation_r2_inheritance.py.fixture", 8, "R2"),
        ("violation_r4_private_class.py.fixture", 4, "R4"),
        ("violation_r6_import_after_code.py.fixture", 4, "R6"),
        ("violation_r6_relative_import.py.fixture", 3, "R6"),
        ("violation_r6_import_in_function.py.fixture", 6, "R6"),
        ("violation_r6_import_in_try.py.fixture", 4, "R6"),
        ("violation_r6_import_in_if.py.fixture", 4, "R6"),
    ],
)
def test_violation_fixture_reports_location_and_rule(
    tmp_path, fixture_name, line, rule
):
    destination = fixture_name.removesuffix(".fixture")
    path = _install_fixture(tmp_path, fixture_name, f"src/cassiopeia/{destination}")
    result = _run_stylecheck(tmp_path)
    _assert_violation(result, path, line, rule)


def test_exempt_strict_fixture_passes(tmp_path):
    _install_fixture(tmp_path, "exempt_strict.py.fixture", "src/cassiopeia/exempt_strict.py")
    result = _run_stylecheck(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == ""


def test_exempt_tests_fixture_passes(tmp_path):
    _install_fixture(tmp_path, "exempt_tests.py.fixture", "tests/exempt_tests.py")
    result = _run_stylecheck(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == ""


def test_strict_scope_flags_module_level_helpers(tmp_path):
    path = _install_fixture(tmp_path, "exempt_tests.py.fixture", "src/cassiopeia/exempt_tests.py")
    result = _run_stylecheck(tmp_path)
    for line in (8, 13, 17):
        _assert_violation(result, path, line, "R1")
    assert f"{_display(path, REPO_ROOT)}:18:" not in result.stdout


def test_tests_scope_enforces_r2_r4_r6(tmp_path):
    path = _install_fixture(
        tmp_path, "violation_tests_r2_r4_r6.py.fixture", "tests/test_bad.py"
    )
    result = _run_stylecheck(tmp_path)
    _assert_violation(result, path, 10, "R2")
    _assert_violation(result, path, 14, "R4")
    _assert_violation(result, path, 3, "R6")


def test_checker_itself_passes_strict_rules():
    result = _run_stylecheck(SRC_DIR / "cassiopeia" / "stylecheck")
    assert result.returncode == 0, result.stdout + result.stderr


def test_repository_passes_stylecheck():
    result = _run_stylecheck()
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == ""


def test_default_scan_uses_repository_root(tmp_path):
    bad = _install_fixture(tmp_path, "violation_r1_free_function.py.fixture", "src/cassiopeia/bad.py")
    _install_fixture(tmp_path, "exempt_tests.py.fixture", "tests/test_ok.py")
    result = _run_stylecheck(cwd=tmp_path)
    _assert_violation(result, bad, 4, "R1", cwd=tmp_path)
    assert "test_ok.py" not in result.stdout


def test_default_scan_includes_all_source_packages(tmp_path):
    bad = _install_fixture(tmp_path, "violation_r1_free_function.py.fixture", "src/pyxis/bad.py")
    result = _run_stylecheck(cwd=tmp_path)
    _assert_violation(result, bad, 4, "R1", cwd=tmp_path)


def test_missing_path_is_checker_error(tmp_path):
    result = _run_stylecheck(tmp_path / "does_not_exist.py")
    assert result.returncode == 2
    assert result.stderr.strip() != ""


def test_syntax_error_is_checker_error(tmp_path):
    path = tmp_path / "src" / "cassiopeia" / "broken.py"
    path.parent.mkdir(parents=True)
    path.write_text("def broken(:\n", encoding="utf-8")
    result = _run_stylecheck(tmp_path)
    assert result.returncode == 2
    assert "broken.py" in result.stderr


def test_ast_fallback_when_ruff_is_unavailable(tmp_path):
    path = _install_fixture(
        tmp_path, "violation_r6_relative_import.py.fixture", "src/cassiopeia/bad.py"
    )
    result = _run_stylecheck(tmp_path, env={"PATH": ""})
    _assert_violation(result, path, 3, "R6")


def test_imported_interface_and_exception_bases_are_exempt(tmp_path):
    _install_fixture(
        tmp_path,
        "exempt_interface_module.py.fixture",
        "src/cassiopeia/exempt_interface_module.py",
    )
    _install_fixture(
        tmp_path,
        "exempt_interface_consumer.py.fixture",
        "src/cassiopeia/exempt_interface_consumer.py",
    )
    result = _run_stylecheck(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == ""


def _install_local_models(tmp_path):
    return _install_fixture(
        tmp_path, "r2_local_models.py.fixture", "src/cassiopeia/r2_local_models.py"
    )


def test_r2_local_module_alias_base_is_reported(tmp_path):
    _install_local_models(tmp_path)
    path = _install_fixture(
        tmp_path,
        "violation_r2_local_module_alias.py.fixture",
        "src/cassiopeia/violation_r2_local_module_alias.py",
    )
    result = _run_stylecheck(tmp_path)
    _assert_violation(result, path, 8, "R2")


def test_r2_qualified_local_base_is_reported(tmp_path):
    _install_local_models(tmp_path)
    path = _install_fixture(
        tmp_path,
        "violation_r2_qualified_base.py.fixture",
        "src/cassiopeia/violation_r2_qualified_base.py",
    )
    result = _run_stylecheck(tmp_path)
    _assert_violation(result, path, 9, "R2")
    _assert_violation(result, path, 13, "R2")


def test_r2_fake_error_base_is_reported(tmp_path):
    _install_local_models(tmp_path)
    path = _install_fixture(
        tmp_path,
        "violation_r2_fake_error_base.py.fixture",
        "src/cassiopeia/violation_r2_fake_error_base.py",
    )
    result = _run_stylecheck(tmp_path)
    _assert_violation(result, path, 12, "R2")
    _assert_violation(result, path, 16, "R2")


def test_r2_dataclass_inheritance_is_reported(tmp_path):
    path = _install_fixture(
        tmp_path,
        "violation_r2_dataclass_inheritance.py.fixture",
        "src/cassiopeia/violation_r2_dataclass_inheritance.py",
    )
    result = _run_stylecheck(tmp_path)
    _assert_violation(result, path, 13, "R2")


def test_r2_local_interface_exception_and_third_party_bases_are_exempt(tmp_path):
    _install_local_models(tmp_path)
    _install_fixture(
        tmp_path,
        "exempt_r2_local_bases.py.fixture",
        "src/cassiopeia/exempt_r2_local_bases.py",
    )
    result = _run_stylecheck(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == ""


def test_r4_utility_class_names_are_reported(tmp_path):
    path = _install_fixture(
        tmp_path,
        "violation_r4_utility_class.py.fixture",
        "src/cassiopeia/violation_r4_utility_class.py",
    )
    result = _run_stylecheck(tmp_path)
    for line in (4, 8, 12, 16):
        _assert_violation(result, path, line, "R4")


def test_r4_nested_classes_are_reported(tmp_path):
    path = _install_fixture(
        tmp_path,
        "violation_r4_nested_class.py.fixture",
        "src/cassiopeia/violation_r4_nested_class.py",
    )
    result = _run_stylecheck(tmp_path)
    _assert_violation(result, path, 5, "R4")
    _assert_violation(result, path, 9, "R4")


@pytest.mark.parametrize("env", [None, {"PATH": ""}])
def test_same_line_imports_report_each_violation(tmp_path, env):
    path = _install_fixture(
        tmp_path,
        "violation_r6_same_line_imports.py.fixture",
        "src/cassiopeia/violation_r6_same_line_imports.py",
    )
    result = _run_stylecheck(tmp_path, env=env)
    prefix = f"{_display(path, REPO_ROOT)}:4: R6"
    assert result.returncode == 1, result.stdout + result.stderr
    assert result.stdout.count(prefix) == 2, result.stdout


@pytest.mark.parametrize("env", [None, {"PATH": ""}])
def test_import_after_code_reported_once(tmp_path, env):
    path = _install_fixture(
        tmp_path,
        "violation_r6_import_after_code.py.fixture",
        "src/cassiopeia/violation_r6_import_after_code.py",
    )
    result = _run_stylecheck(tmp_path, env=env)
    prefix = f"{_display(path, REPO_ROOT)}:4: R6"
    assert result.returncode == 1, result.stdout + result.stderr
    assert result.stdout.count(prefix) == 1, result.stdout


@pytest.mark.parametrize("env", [None, {"PATH": ""}])
def test_relative_import_reported_once(tmp_path, env):
    path = _install_fixture(
        tmp_path,
        "violation_r6_relative_import.py.fixture",
        "src/cassiopeia/violation_r6_relative_import.py",
    )
    result = _run_stylecheck(tmp_path, env=env)
    prefix = f"{_display(path, REPO_ROOT)}:3: R6"
    assert result.returncode == 1, result.stdout + result.stderr
    assert result.stdout.count(prefix) == 1, result.stdout
