"""Behavior tests for `pyxis evaluate` and the baseline policies at the CLI seam."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cassiopeia.synth.page import FlatPageRenderer
from pyxis.env import PyxisEnv

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"


def run_pyxis(*args, cwd=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    return subprocess.run(
        [sys.executable, "-m", "pyxis", *[str(a) for a in args]],
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.fixture(scope="module")
def prepared_paired(tmp_path_factory):
    """A tiny paired synthetic dataset prepared into deterministic splits."""
    root = tmp_path_factory.mktemp("paired_data")
    manifest = write_synthetic_dataset(
        root / "data",
        count=2,
        seed=7,
        content="text",
        geometry="homography",
        photometric="none",
        width=320,
        height=420,
        split="val",
    )
    prepared = root / "prepared"
    result = run_pyxis(
        "prepare", "--manifest", manifest, "--output", prepared
    )
    assert result.returncode == 0, result.stderr
    return manifest, prepared


def evaluate_args(manifest, prepared, output, **overrides):
    options = {
        "manifest": manifest,
        "prepared": prepared,
        "split": "val",
        "policy": "fixed_order",
        "reward-mode": "unpaired",
        "max-steps": 6,
        "step-cost": 0.1,
        "seed": 0,
        "preview-size": 64,
        "output": output,
    }
    options.update(overrides)
    args = ["evaluate"]
    for key, value in options.items():
        if value is None:
            continue
        args.extend([f"--{key}", value])
    return args


def load_report(output):
    return json.loads((Path(output) / "report.json").read_text(encoding="utf-8"))


def write_synthetic_dataset(out, **options):
    args = ["synthetic", "--output", out]
    for key, value in options.items():
        args.extend([f"--{key.replace('_', '-')}", value])
    result = run_pyxis(*args)
    assert result.returncode == 0, result.stderr
    return Path(out) / "manifest.json"


# ---------------------------------------------------------------------------
# Slice 1: fixed-order baseline, inference nop termination, JSON + Markdown
# ---------------------------------------------------------------------------


def test_evaluate_fixed_order_writes_json_and_markdown_report(prepared_paired, tmp_path):
    manifest, prepared = prepared_paired
    output = tmp_path / "eval_fixed"

    result = run_pyxis(*evaluate_args(manifest, prepared, output))

    assert result.returncode == 0, result.stderr
    assert (output / "report.json").is_file()
    assert (output / "report.md").is_file()

    report = load_report(output)
    assert report["version"] == 1
    assert report["config"]["policy"] == "fixed_order"
    assert report["config"]["reward_mode"] == "unpaired"
    assert report["config"]["split"] == "val"
    assert report["config"]["max_steps"] == 6
    assert report["config"]["step_cost"] == pytest.approx(0.1)

    policy_report = report["policies"][0]
    assert policy_report["name"] == "fixed_order"
    assert policy_report["num_pages"] == 2
    assert len(policy_report["per_page"]) == 2

    # Fixed order runs flat, curved, crease, photo, then nop terminates inference.
    for page in policy_report["per_page"]:
        assert page["termination_reason"] == "nop"
        assert page["steps_used"] == 5
        assert page["actions"] == ["flat", "curved", "crease", "photo", "nop"]
        assert page["terminal_reward"] == pytest.approx(
            page["reward_components"]["total"]
        )

    assert policy_report["termination_reasons"] == {"nop": 2}
    assert policy_report["steps"]["mean"] == pytest.approx(5.0)
    assert policy_report["steps"]["distribution"] == {"5": 2}
    assert "not_applicable_ratio" in policy_report
    assert "terminal_reward" in policy_report
    assert "reward_components" in policy_report
    assert "restoration_metrics" in policy_report

    markdown = (output / "report.md").read_text(encoding="utf-8")
    assert "fixed_order" in markdown
    assert "nop" in markdown
    assert "not_applicable" in markdown


# ---------------------------------------------------------------------------
# Slice 2: uniform random baseline is seeded and obeys inference termination
# ---------------------------------------------------------------------------


def test_evaluate_random_baseline_is_seeded_and_obeys_inference_termination(
    prepared_paired, tmp_path
):
    manifest, prepared = prepared_paired
    first = tmp_path / "random_a"
    second = tmp_path / "random_b"

    result_a = run_pyxis(
        *evaluate_args(
            manifest,
            prepared,
            first,
            policy="random",
            seed=11,
            **{"max-steps": 5},
        )
    )
    result_b = run_pyxis(
        *evaluate_args(
            manifest,
            prepared,
            second,
            policy="random",
            seed=11,
            **{"max-steps": 5},
        )
    )

    assert result_a.returncode == 0, result_a.stderr
    assert result_b.returncode == 0, result_b.stderr
    report_a = load_report(first)
    report_b = load_report(second)
    policy_a = report_a["policies"][0]
    policy_b = report_b["policies"][0]
    assert policy_a["name"] == "random"
    assert policy_a["per_page"] == policy_b["per_page"]
    assert policy_a["steps"] == policy_b["steps"]

    for page in policy_a["per_page"]:
        assert page["steps_used"] == len(page["actions"])
        assert page["steps_used"] <= 5
        assert page["termination_reason"] in {"nop", "max_steps"}
        if page["termination_reason"] == "nop":
            assert page["actions"][-1] == "nop"
        else:
            assert page["steps_used"] == 5
    assert set(policy_a["termination_reasons"]) <= {"nop", "max_steps"}


# ---------------------------------------------------------------------------
# Slice 3: greedy baseline uses public tool reports and stops with nop
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def prepared_clean(tmp_path_factory):
    root = tmp_path_factory.mktemp("clean_data")
    manifest = write_synthetic_dataset(
        root / "data",
        count=1,
        seed=3,
        content="text",
        geometry="none",
        photometric="none",
        width=160,
        height=200,
        split="val",
    )
    prepared = root / "prepared"
    result = run_pyxis(
        "prepare", "--manifest", manifest, "--output", prepared
    )
    assert result.returncode == 0, result.stderr
    return manifest, prepared


def test_evaluate_greedy_picks_reported_improvement_then_stops_with_nop(
    prepared_paired, tmp_path
):
    manifest, prepared = prepared_paired
    output = tmp_path / "eval_greedy"

    result = run_pyxis(
        *evaluate_args(manifest, prepared, output, policy="greedy", **{"max-steps": 4})
    )

    assert result.returncode == 0, result.stderr
    policy_report = load_report(output)["policies"][0]
    assert policy_report["name"] == "greedy"
    for page in policy_report["per_page"]:
        assert page["actions"][0] == "flat"
        assert page["termination_reason"] == "nop"
        assert page["actions"][-1] == "nop"
        assert page["steps_used"] == len(page["actions"])
        assert page["steps_used"] <= 4


def test_evaluate_greedy_stops_immediately_on_clean_page(prepared_clean, tmp_path):
    manifest, prepared = prepared_clean
    output = tmp_path / "eval_greedy_clean"

    result = run_pyxis(
        *evaluate_args(manifest, prepared, output, policy="greedy", **{"max-steps": 4})
    )

    assert result.returncode == 0, result.stderr
    policy_report = load_report(output)["policies"][0]
    page = policy_report["per_page"][0]
    assert page["actions"] == ["nop"]
    assert page["termination_reason"] == "nop"
    assert page["steps_used"] == 1
    assert policy_report["termination_reasons"] == {"nop": 1}


# ---------------------------------------------------------------------------
# Slice 4: checkpoint policy loads through the same evaluation interface
# ---------------------------------------------------------------------------


def test_evaluate_checkpoint_policy_matches_baseline_interface(
    prepared_paired, tmp_path
):
    manifest, prepared = prepared_paired
    baseline_output = tmp_path / "baseline"
    checkpoint_output = tmp_path / "checkpoint"
    checkpoint = tmp_path / "policy.json"
    checkpoint.write_text(
        json.dumps(
            {
                "format": "pyxis-policy-v1",
                "policy": {
                    "type": "fixed_order",
                    "actions": ["flat", "curved", "crease", "photo"],
                },
            }
        ),
        encoding="utf-8",
    )

    baseline = run_pyxis(
        *evaluate_args(manifest, prepared, baseline_output, policy="fixed_order")
    )
    loaded = run_pyxis(
        *evaluate_args(
            manifest,
            prepared,
            checkpoint_output,
            policy="checkpoint",
            checkpoint=checkpoint,
        )
    )

    assert baseline.returncode == 0, baseline.stderr
    assert loaded.returncode == 0, loaded.stderr
    baseline_report = load_report(baseline_output)
    checkpoint_report = load_report(checkpoint_output)
    assert checkpoint_report["config"]["policy"] == "checkpoint"
    assert checkpoint_report["config"]["checkpoint_format"] == "pyxis-policy-v1"
    baseline_policy = baseline_report["policies"][0]
    checkpoint_policy = checkpoint_report["policies"][0]
    assert set(checkpoint_policy) == set(baseline_policy)
    assert checkpoint_policy["per_page"] == baseline_policy["per_page"]
    assert checkpoint_policy["terminal_reward"] == baseline_policy["terminal_reward"]
    assert checkpoint_policy["steps"] == baseline_policy["steps"]
    assert "pyxis-policy-v1" in (checkpoint_output / "report.md").read_text(
        encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Slice 5: paired/unpaired consistency and greedy reference isolation
# ---------------------------------------------------------------------------


def test_evaluate_paired_mode_reports_reward_components_and_consistency(
    prepared_paired, tmp_path
):
    manifest, prepared = prepared_paired
    output = tmp_path / "eval_paired"

    result = run_pyxis(
        *evaluate_args(
            manifest,
            prepared,
            output,
            policy="fixed_order",
            **{"reward-mode": "paired"},
        )
    )

    assert result.returncode == 0, result.stderr
    report = load_report(output)
    assert report["config"]["reward_mode"] == "paired"
    policy_report = report["policies"][0]
    assert "geometry_gain" in policy_report["restoration_metrics"]
    assert "final_geometry_error" in policy_report["reward_components"]
    consistency = policy_report["consistency"]
    assert consistency["available"] is True
    assert consistency["num_paired_samples"] == 2
    assert "spearman_rank_correlation" in consistency
    assert "mean_abs_difference" in consistency
    for page in policy_report["per_page"]:
        assert page["consistency"] is not None
        assert "paired_reward" in page["consistency"]
        assert "unpaired_reward" in page["consistency"]
    markdown = (output / "report.md").read_text(encoding="utf-8")
    assert "Paired / unpaired consistency" in markdown


def test_evaluate_unpaired_mode_on_paired_split_still_reports_consistency(
    prepared_paired, tmp_path
):
    manifest, prepared = prepared_paired
    output = tmp_path / "eval_unpaired_consistency"

    result = run_pyxis(
        *evaluate_args(
            manifest,
            prepared,
            output,
            policy="fixed_order",
            **{"reward-mode": "unpaired"},
        )
    )

    assert result.returncode == 0, result.stderr
    consistency = load_report(output)["policies"][0]["consistency"]
    assert consistency["available"] is True
    assert consistency["num_paired_samples"] == 2


@pytest.fixture(scope="module")
def prepared_unpaired(tmp_path_factory):
    root = tmp_path_factory.mktemp("unpaired_data")
    manifest = write_synthetic_dataset(
        root / "data",
        count=1,
        seed=5,
        content="text",
        geometry="homography",
        photometric="none",
        width=160,
        height=200,
        split="val",
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    for entry in payload["entries"]:
        entry["kind"] = "unpaired"
        entry.pop("reference_path", None)
        entry.pop("reference_checksum", None)
    manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    prepared = root / "prepared"
    result = run_pyxis(
        "prepare", "--manifest", manifest, "--output", prepared
    )
    assert result.returncode == 0, result.stderr
    return manifest, prepared


def test_evaluate_unpaired_split_reports_consistency_unavailable(
    prepared_unpaired, tmp_path
):
    manifest, prepared = prepared_unpaired
    output = tmp_path / "eval_unpaired_only"

    result = run_pyxis(
        *evaluate_args(
            manifest,
            prepared,
            output,
            policy="greedy",
            **{"reward-mode": "unpaired"},
        )
    )

    assert result.returncode == 0, result.stderr
    consistency = load_report(output)["policies"][0]["consistency"]
    assert consistency["available"] is False
    assert consistency["num_paired_samples"] == 0
    assert consistency["spearman_rank_correlation"] is None
    assert "reason" in consistency


def test_greedy_actions_do_not_depend_on_clean_reference_pages(
    prepared_paired, tmp_path
):
    manifest, prepared = prepared_paired
    data_dir = Path(manifest).parent
    altered_dir = tmp_path / "altered_data"
    shutil.copytree(data_dir, altered_dir)
    altered_manifest = altered_dir / "manifest.json"
    payload = json.loads(altered_manifest.read_text(encoding="utf-8"))
    rng = np.random.default_rng(123)
    for entry in payload["entries"]:
        ref_path = altered_dir / entry["reference_path"]
        image = rng.integers(0, 256, size=(200, 160, 3), dtype=np.uint8)
        Image.fromarray(image).save(ref_path)
        entry["reference_checksum"] = hashlib.sha256(ref_path.read_bytes()).hexdigest()
    altered_manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    altered_prepared = tmp_path / "altered_prepared"
    prep = run_pyxis(
        "prepare", "--manifest", altered_manifest, "--output", altered_prepared
    )
    assert prep.returncode == 0, prep.stderr

    original_out = tmp_path / "greedy_original"
    altered_out = tmp_path / "greedy_altered"
    first = run_pyxis(
        *evaluate_args(
            manifest,
            prepared,
            original_out,
            policy="greedy",
            **{"reward-mode": "paired"},
        )
    )
    second = run_pyxis(
        *evaluate_args(
            altered_manifest,
            altered_prepared,
            altered_out,
            policy="greedy",
            **{"reward-mode": "paired"},
        )
    )

    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    original_pages = load_report(original_out)["policies"][0]["per_page"]
    altered_pages = load_report(altered_out)["policies"][0]["per_page"]
    assert [page["actions"] for page in original_pages] == [
        page["actions"] for page in altered_pages
    ]
    assert [page["action_statuses"] for page in original_pages] == [
        page["action_statuses"] for page in altered_pages
    ]


# ---------------------------------------------------------------------------
# Slice 6: data/config errors return non-zero and artifacts stay out of git
# ---------------------------------------------------------------------------


def test_evaluate_research_eval_requires_explicit_opt_in(prepared_paired, tmp_path):
    source_manifest, _prepared = prepared_paired
    root = tmp_path / "research_data"
    shutil.copytree(Path(source_manifest).parent, root)
    manifest = root / "manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    for entry in payload["entries"]:
        entry["license_status"] = "unclear"
        entry["usage"] = "research_eval"
    manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    prepared = tmp_path / "research_prepared"
    prep = run_pyxis("prepare", "--manifest", manifest, "--output", prepared)
    assert prep.returncode == 0, prep.stderr

    rejected = run_pyxis(
        *evaluate_args(manifest, prepared, tmp_path / "rejected", split="test")
    )
    assert rejected.returncode != 0
    assert "allow-research-eval" in rejected.stderr
    accepted = run_pyxis(
        *evaluate_args(manifest, prepared, tmp_path / "accepted", split="test"),
        "--allow-research-eval",
    )
    assert accepted.returncode == 0, accepted.stderr
    assert load_report(tmp_path / "accepted")["config"]["allow_research_eval"] is True


def test_evaluate_missing_manifest_returns_nonzero(tmp_path):
    output = tmp_path / "missing_manifest_out"
    result = run_pyxis(
        *evaluate_args(tmp_path / "nope.json", tmp_path / "prepared", output)
    )

    assert result.returncode != 0
    assert result.stderr.strip()
    assert not (output / "report.json").exists()


def test_evaluate_missing_prepared_output_returns_nonzero(prepared_paired, tmp_path):
    manifest, _ = prepared_paired
    output = tmp_path / "missing_prepared_out"
    result = run_pyxis(
        *evaluate_args(manifest, tmp_path / "not_prepared", output)
    )

    assert result.returncode != 0
    assert "prepare" in result.stderr.lower() or "frozen" in result.stderr.lower()
    assert not (output / "report.json").exists()


def test_evaluate_paired_mode_on_unpaired_split_returns_nonzero(
    prepared_unpaired, tmp_path
):
    manifest, prepared = prepared_unpaired
    output = tmp_path / "paired_on_unpaired"
    result = run_pyxis(
        *evaluate_args(
            manifest, prepared, output, **{"reward-mode": "paired"}
        )
    )

    assert result.returncode != 0
    assert "reference" in result.stderr.lower()
    assert not (output / "report.json").exists()


def test_evaluate_checkpoint_errors_return_nonzero(prepared_paired, tmp_path):
    manifest, prepared = prepared_paired
    missing_output = tmp_path / "missing_checkpoint"
    missing = run_pyxis(
        *evaluate_args(
            manifest, prepared, missing_output, policy="checkpoint"
        )
    )
    assert missing.returncode != 0
    assert "checkpoint" in missing.stderr.lower()
    assert not (missing_output / "report.json").exists()

    bad_checkpoint = tmp_path / "bad.json"
    bad_checkpoint.write_text("{not json", encoding="utf-8")
    bad_output = tmp_path / "bad_checkpoint"
    bad = run_pyxis(
        *evaluate_args(
            manifest,
            prepared,
            bad_output,
            policy="checkpoint",
            checkpoint=bad_checkpoint,
        )
    )
    assert bad.returncode != 0
    assert "checkpoint" in bad.stderr.lower()
    assert not (bad_output / "report.json").exists()

    unknown_checkpoint = tmp_path / "unknown.json"
    unknown_checkpoint.write_text(
        json.dumps({"format": "unknown-format", "policy": {}}), encoding="utf-8"
    )
    unknown_output = tmp_path / "unknown_checkpoint"
    unknown = run_pyxis(
        *evaluate_args(
            manifest,
            prepared,
            unknown_output,
            policy="checkpoint",
            checkpoint=unknown_checkpoint,
        )
    )
    assert unknown.returncode != 0
    assert "unknown-format" in unknown.stderr
    assert not (unknown_output / "report.json").exists()


def test_evaluate_invalid_config_returns_nonzero(prepared_paired, tmp_path):
    manifest, prepared = prepared_paired
    output = tmp_path / "invalid_config"
    result = run_pyxis(
        *evaluate_args(manifest, prepared, output, **{"max-steps": 0})
    )

    assert result.returncode != 0
    assert "max_steps" in result.stderr
    assert not (output / "report.json").exists()


def test_evaluate_refuses_output_inside_git_repository(prepared_paired):
    manifest, prepared = prepared_paired
    forbidden = REPO_ROOT / "eval_artifacts_forbidden_output"
    try:
        result = run_pyxis(*evaluate_args(manifest, prepared, forbidden))
        assert result.returncode != 0
        assert "git" in result.stderr.lower()
        assert not (forbidden / "report.json").exists()
    finally:
        if forbidden.exists():
            shutil.rmtree(forbidden)


def test_env_action_reports_expose_public_reports_without_mutating_state():
    page = FlatPageRenderer().render("text", 160, 200, seed=0)
    env = PyxisEnv(pages=[page], mode="inference", max_steps=4, preview_size=64)
    env.reset()
    state_before = env.state

    reports = env.action_reports()

    assert set(reports) == {"nop", "flat", "curved", "crease", "photo"}
    for report in reports.values():
        assert {
            "status",
            "reason",
            "degradation_before",
            "degradation_after",
            "estimated_gain",
        } <= set(report)
        assert "reference" not in json.dumps(report).lower()
    assert env.state is state_before
    assert env.state.steps_used == 0
