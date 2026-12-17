"""Behavior tests for `pyxis train` (CleanRL-style PPO loop) at the CLI seam."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
WIDTH = 96
HEIGHT = 128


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
        timeout=180,
    )


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_synthetic_dataset(out, **options):
    args = ["synthetic", "--output", out]
    for key, value in options.items():
        args.extend([f"--{key.replace('_', '-')}", value])
    result = run_pyxis(*args)
    assert result.returncode == 0, result.stderr
    return Path(out) / "manifest.json"


def make_paired_dataset(tmp_path, *, count=1, seed=0, geometry="homography"):
    data_dir = tmp_path / "data"
    manifest = write_synthetic_dataset(
        data_dir,
        count=count,
        seed=seed,
        content="text",
        geometry=geometry,
        photometric="none",
        width=WIDTH,
        height=HEIGHT,
        split="train",
    )
    prepared = tmp_path / "prepared"
    result = run_pyxis("prepare", "--manifest", manifest, "--output", prepared)
    assert result.returncode == 0, result.stderr
    return manifest, prepared


def make_unpaired_dataset(tmp_path, *, count=1, seed=0, geometry="homography"):
    paired_dir = tmp_path / "paired_source"
    write_synthetic_dataset(
        paired_dir,
        count=count,
        seed=seed,
        content="text",
        geometry=geometry,
        photometric="none",
        width=WIDTH,
        height=HEIGHT,
        split="train",
    )
    data_dir = tmp_path / "unpaired_data"
    images = data_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    entries = []
    for index in range(count):
        src = paired_dir / "images" / f"synthetic-{seed}-{index:04d}-text-{geometry}.png"
        dst = images / f"unpaired-{index}.png"
        dst.write_bytes(src.read_bytes())
        entries.append(
            {
                "id": f"unpaired-{index}",
                "kind": "unpaired",
                "source": "Pyxis test fixture (synthetic page)",
                "download_channel": "local fixture",
                "license": "CC0-1.0",
                "terms": "https://creativecommons.org/publicdomain/zero/1.0/",
                "license_status": "verified",
                "checksum": sha256(dst),
                "group": f"unpaired-group-{index}",
                "path": dst.relative_to(data_dir).as_posix(),
                "usage": "train",
                "split": "train",
            }
        )
    manifest = data_dir / "manifest.json"
    manifest.write_text(
        json.dumps({"version": 1, "entries": entries}, indent=2), encoding="utf-8"
    )
    prepared = tmp_path / "prepared_unpaired"
    result = run_pyxis("prepare", "--manifest", manifest, "--output", prepared)
    assert result.returncode == 0, result.stderr
    return manifest, prepared


def train_args(manifest, prepared, output, *, extra=()):
    return (
        "train",
        "--manifest",
        manifest,
        "--prepared",
        prepared,
        "--output",
        output,
        "--split",
        "train",
        "--max-steps",
        "2",
        "--preview-size",
        "16",
        "--hidden-dim",
        "8",
        "--pages-per-iteration",
        "1",
        "--update-epochs",
        "1",
        "--step-cost",
        "0.25",
        *extra,
    )


def read_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ---------------------------------------------------------------------------
# Slice 1: paired terminal reward end-to-end smoke run
# ---------------------------------------------------------------------------


def test_train_paired_smoke_run_writes_config_metrics_checkpoint_and_report(tmp_path):
    manifest, prepared = make_paired_dataset(tmp_path)
    output = tmp_path / "run"

    result = run_pyxis(
        *train_args(
            manifest,
            prepared,
            output,
            extra=("--reward-mode", "paired", "--seed", "3", "--iterations", "1", "--smoke"),
        )
    )

    assert result.returncode == 0, result.stderr

    snapshot = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert snapshot["config"]["reward_mode"] == "paired"
    assert snapshot["config"]["split"] == "train"
    assert snapshot["config"]["seed"] == 3
    assert snapshot["manifest_checksum"] == sha256(manifest)
    assert snapshot["smoke_run"] is True

    metrics = read_jsonl(output / "metrics.jsonl")
    assert len(metrics) == 1
    assert metrics[0]["iteration"] == 1
    assert metrics[0]["mean_steps"] == 2.0
    assert math.isclose(metrics[0]["mean_step_cost"], 0.5)
    assert math.isclose(
        metrics[0]["mean_reward"],
        metrics[0]["mean_quality_gain"] - metrics[0]["mean_step_cost"],
    )

    trajectories = read_jsonl(output / "trajectories.jsonl")
    assert len(trajectories) == 1
    manifest_entries = json.loads(manifest.read_text(encoding="utf-8"))["entries"]
    assert trajectories[0]["sample_id"] == manifest_entries[0]["id"]
    assert trajectories[0]["sample_group"] == manifest_entries[0]["group"]
    assert trajectories[0]["sample_split"] == "train"
    assert trajectories[0]["termination_reason"] == "max_steps"
    assert len(trajectories[0]["actions"]) == 2
    assert trajectories[0]["reward_components"] is not None

    assert (output / "checkpoint_latest.pt").is_file()
    assert (output / "checkpoint_best.pt").is_file()

    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["smoke_run"] is True
    assert "does not claim convergence" in report["disclaimer"].lower()
    assert report["iterations_completed"] == 1
    assert report["inference_check"]["checkpoint_reloaded"] is True
    assert report["inference_check"]["nop_termination"]["terminated"] is True
    assert (
        report["inference_check"]["nop_termination"]["termination_reason"] == "nop"
    )
    assert report["inference_check"]["policy"]["termination_reason"] in {
        "nop",
        "max_steps",
    }

    markdown = (output / "report.md").read_text(encoding="utf-8")
    assert "smoke" in markdown.lower()
    assert "does not claim convergence" in markdown.lower()


# ---------------------------------------------------------------------------
# Slice 2: resumable checkpoint and deterministic fixed-seed runs
# ---------------------------------------------------------------------------


def test_train_resume_continues_from_checkpoint_like_uninterrupted_run(tmp_path):
    manifest, prepared = make_paired_dataset(tmp_path)
    uninterrupted = tmp_path / "uninterrupted"
    resumed = tmp_path / "resumed"

    result = run_pyxis(
        *train_args(
            manifest,
            prepared,
            uninterrupted,
            extra=("--reward-mode", "paired", "--seed", "7", "--iterations", "2"),
        )
    )
    assert result.returncode == 0, result.stderr
    result = run_pyxis(
        *train_args(
            manifest,
            prepared,
            resumed,
            extra=("--reward-mode", "paired", "--seed", "7", "--iterations", "1"),
        )
    )
    assert result.returncode == 0, result.stderr

    result = run_pyxis(
        "train",
        "--resume",
        resumed / "checkpoint_latest.pt",
        "--iterations",
        "2",
    )
    assert result.returncode == 0, result.stderr

    expected = read_jsonl(uninterrupted / "metrics.jsonl")
    actual = read_jsonl(resumed / "metrics.jsonl")
    assert [m["iteration"] for m in actual] == [1, 2]
    for key in (
        "mean_reward",
        "mean_quality_gain",
        "mean_step_cost",
        "policy_loss",
        "value_loss",
        "entropy",
        "action_counts",
    ):
        assert actual[1][key] == pytest.approx(expected[1][key], abs=1e-5), key

    report = json.loads((resumed / "report.json").read_text(encoding="utf-8"))
    assert report["iterations_completed"] == 2
    assert report["resume"]["resumed_from"] is not None
    assert report["resume"]["start_iteration"] == 2


def test_train_resume_discards_records_after_checkpoint_iteration(tmp_path):
    manifest, prepared = make_paired_dataset(tmp_path)
    output = tmp_path / "truncated_resume"
    result = run_pyxis(
        *train_args(
            manifest, prepared, output,
            extra=("--reward-mode", "paired", "--seed", "19", "--iterations", "1"),
        )
    )
    assert result.returncode == 0, result.stderr
    iteration_one_checkpoint = tmp_path / "iteration-one.pt"
    iteration_one_checkpoint.write_bytes((output / "checkpoint_latest.pt").read_bytes())
    result = run_pyxis(
        "train", "--resume", output / "checkpoint_latest.pt", "--iterations", "2"
    )
    assert result.returncode == 0, result.stderr
    for filename in ("metrics.jsonl", "trajectories.jsonl"):
        path = output / filename
        records = read_jsonl(path)
        assert [record["iteration"] for record in records] == [1, 2]
        stale = dict(records[1])
        stale["iteration"] = 3
        path.write_text(json.dumps(records[0]) + "\n" + json.dumps(stale) + "\n", encoding="utf-8")

    result = run_pyxis(
        "train", "--resume", iteration_one_checkpoint, "--iterations", "2"
    )
    assert result.returncode == 0, result.stderr
    assert [record["iteration"] for record in read_jsonl(output / "metrics.jsonl")] == [1, 2]
    trajectories = read_jsonl(output / "trajectories.jsonl")
    assert [record["iteration"] for record in trajectories] == [1, 2]
    assert len(trajectories) == 2


def test_train_resume_without_val_split_explicitly_records_train_batch_fallback(tmp_path):
    manifest, prepared = make_paired_dataset(tmp_path)
    output = tmp_path / "no_val"
    result = run_pyxis(
        *train_args(
            manifest, prepared, output,
            extra=("--reward-mode", "paired", "--iterations", "1"),
        )
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["checkpoint"]["selection_split"] == "train"
    assert report["checkpoint"]["selection_fallback"] == "train_batch_no_val_split"
    metric = read_jsonl(output / "metrics.jsonl")[0]
    assert metric["validation_reward"] is None
    assert metric["best_selection_reward"] is not None


def test_train_best_checkpoint_uses_val_reward_at_fixed_interval(tmp_path):
    manifest, prepared = make_paired_dataset(tmp_path, count=2)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["entries"][1]["split"] = "val"
    manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    prepared = tmp_path / "prepared_with_val"
    result = run_pyxis("prepare", "--manifest", manifest, "--output", prepared)
    assert result.returncode == 0, result.stderr
    output = tmp_path / "validated_best"
    result = run_pyxis(
        *train_args(
            manifest, prepared, output,
            extra=("--reward-mode", "paired", "--iterations", "1"),
        )
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["checkpoint"]["selection_split"] == "val"
    assert report["checkpoint"]["selection_fallback"] is None
    metric = read_jsonl(output / "metrics.jsonl")[0]
    assert metric["validation_reward"] is not None
    assert report["checkpoint"]["best_reward"] == metric["validation_reward"]
    validation = json.loads(
        (output / "validation" / "iteration-000001" / "report.json").read_text(
            encoding="utf-8"
        )
    )
    assert validation["config"]["split"] == "val"


def test_train_resume_new_output_reselects_best_instead_of_keeping_stale_reward(tmp_path):
    manifest, prepared = make_paired_dataset(tmp_path)
    original = tmp_path / "original"
    result = run_pyxis(
        *train_args(manifest, prepared, original, extra=("--iterations", "1"))
    )
    assert result.returncode == 0, result.stderr
    old_best = json.loads((original / "report.json").read_text(encoding="utf-8"))[
        "checkpoint"
    ]["best_reward"]
    resumed = tmp_path / "new_output"
    result = run_pyxis(
        "train", "--resume", original / "checkpoint_latest.pt", "--output", resumed
    )
    assert result.returncode == 0, result.stderr
    checkpoint = json.loads((resumed / "report.json").read_text(encoding="utf-8"))[
        "checkpoint"
    ]
    assert checkpoint["best_reward"] is None
    assert checkpoint["best_reward"] != old_best
    assert (resumed / "checkpoint_best.pt").is_file()


def test_train_resume_rejects_incompatible_config(tmp_path):
    manifest, prepared = make_paired_dataset(tmp_path)
    output = tmp_path / "run"
    result = run_pyxis(
        *train_args(
            manifest,
            prepared,
            output,
            extra=("--reward-mode", "paired", "--seed", "1", "--iterations", "1"),
        )
    )
    assert result.returncode == 0, result.stderr

    result = run_pyxis(
        "train",
        "--resume",
        output / "checkpoint_latest.pt",
        "--iterations",
        "2",
        "--seed",
        "2",
    )

    assert result.returncode != 0
    assert "mismatch" in result.stderr.lower()


def test_train_fixed_seed_repeat_is_deterministic(tmp_path):
    manifest, prepared = make_paired_dataset(tmp_path)
    first = tmp_path / "first"
    second = tmp_path / "second"

    for output in (first, second):
        result = run_pyxis(
            *train_args(
                manifest,
                prepared,
                output,
                extra=("--reward-mode", "paired", "--seed", "11", "--iterations", "1"),
            )
        )
        assert result.returncode == 0, result.stderr

    first_metrics = read_jsonl(first / "metrics.jsonl")
    second_metrics = read_jsonl(second / "metrics.jsonl")
    assert first_metrics[0]["action_counts"] == second_metrics[0]["action_counts"]
    for key in ("mean_reward", "policy_loss", "value_loss", "entropy"):
        assert first_metrics[0][key] == pytest.approx(
            second_metrics[0][key], abs=1e-6
        ), key


# ---------------------------------------------------------------------------
# Slice 3: unpaired reward mode, information isolation, output boundary
# ---------------------------------------------------------------------------


def test_train_unpaired_smoke_run_uses_unpaired_reward_without_references(tmp_path):
    manifest, prepared = make_unpaired_dataset(tmp_path)
    output = tmp_path / "unpaired_run"

    result = run_pyxis(
        *train_args(
            manifest,
            prepared,
            output,
            extra=("--reward-mode", "unpaired", "--seed", "5", "--iterations", "1", "--smoke"),
        )
    )

    assert result.returncode == 0, result.stderr
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["config"]["reward_mode"] == "unpaired"
    assert report["smoke_run"] is True
    assert report["inference_check"]["nop_termination"]["termination_reason"] == "nop"

    trajectories = read_jsonl(output / "trajectories.jsonl")
    components = trajectories[0]["reward_components"]
    assert {"geometry_gain", "photometric_gain", "content_penalty"} <= set(components)
    metrics = read_jsonl(output / "metrics.jsonl")
    assert math.isclose(
        metrics[0]["mean_reward"],
        metrics[0]["mean_quality_gain"] - metrics[0]["mean_step_cost"],
    )


def test_train_paired_mode_rejects_unpaired_data(tmp_path):
    manifest, prepared = make_unpaired_dataset(tmp_path)
    output = tmp_path / "paired_on_unpaired"

    result = run_pyxis(
        *train_args(
            manifest,
            prepared,
            output,
            extra=("--reward-mode", "paired", "--iterations", "1"),
        )
    )

    assert result.returncode != 0
    assert "reference" in result.stderr.lower()
    assert not (output / "report.json").exists()


def test_train_refuses_output_directory_inside_git_repository(tmp_path):
    manifest, prepared = make_paired_dataset(tmp_path)
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    output = repo / "runs" / "exp"

    result = run_pyxis(
        *train_args(
            manifest,
            prepared,
            output,
            extra=("--reward-mode", "paired", "--iterations", "1"),
        )
    )

    assert result.returncode != 0
    assert "git" in result.stderr.lower()
    assert not output.exists()


def test_train_collects_fixed_length_trajectories_per_page_with_step_cost(tmp_path):
    manifest, prepared = make_paired_dataset(tmp_path, count=2)
    output = tmp_path / "multi_page"

    result = run_pyxis(
        *train_args(
            manifest,
            prepared,
            output,
            extra=(
                "--reward-mode",
                "paired",
                "--seed",
                "2",
                "--iterations",
                "1",
                "--pages-per-iteration",
                "2",
            ),
        )
    )

    assert result.returncode == 0, result.stderr
    trajectories = read_jsonl(output / "trajectories.jsonl")
    assert len(trajectories) == 2
    for record in trajectories:
        assert record["steps_used"] == 2
        assert record["termination_reason"] == "max_steps"
        components = record["reward_components"]
        assert math.isclose(
            record["reward"], components["quality_gain"] - components["step_cost"]
        )
    metrics = read_jsonl(output / "metrics.jsonl")
    assert metrics[0]["pages"] == 2
    assert math.isclose(
        metrics[0]["mean_reward"],
        float(np.mean([record["reward"] for record in trajectories])),
    )


def test_trained_checkpoint_loads_through_evaluate_cli(tmp_path):
    manifest, prepared = make_paired_dataset(tmp_path)
    train_output = tmp_path / "train"
    result = run_pyxis(
        *train_args(
            manifest,
            prepared,
            train_output,
            extra=("--reward-mode", "paired", "--seed", "4", "--iterations", "1", "--smoke"),
        )
    )
    assert result.returncode == 0, result.stderr

    eval_output = tmp_path / "eval"
    result = run_pyxis(
        "evaluate",
        "--manifest",
        manifest,
        "--prepared",
        prepared,
        "--split",
        "train",
        "--policy",
        "checkpoint",
        "--checkpoint",
        train_output / "checkpoint_latest.pt",
        "--reward-mode",
        "paired",
        "--max-steps",
        "2",
        "--preview-size",
        "16",
        "--output",
        eval_output,
    )

    assert result.returncode == 0, result.stderr
    report = json.loads((eval_output / "report.json").read_text(encoding="utf-8"))
    assert report["config"]["policy"] == "checkpoint"
    assert report["config"]["checkpoint_format"] == "pyxis-visual-ppo-v1"
    assert report["policies"][0]["name"] == "visual_actor_critic"
    assert report["policies"][0]["num_pages"] == 1


# ---------------------------------------------------------------------------
# Slice 4: policy type selection, baseline training and full tool reports
# ---------------------------------------------------------------------------


def test_train_supports_baseline_policy_type_and_records_full_tool_reports(tmp_path):
    manifest, prepared = make_paired_dataset(tmp_path)
    output = tmp_path / "baseline_run"

    result = run_pyxis(
        *train_args(
            manifest,
            prepared,
            output,
            extra=(
                "--reward-mode",
                "paired",
                "--policy",
                "greedy",
                "--seed",
                "2",
                "--iterations",
                "1",
            ),
        )
    )

    assert result.returncode == 0, result.stderr
    snapshot = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert snapshot["config"]["policy_type"] == "greedy"

    trajectories = read_jsonl(output / "trajectories.jsonl")
    assert len(trajectories) == 1
    record = trajectories[0]
    assert len(record["tool_reports"]) == record["steps_used"]
    for tool_report in record["tool_reports"]:
        assert {
            "action",
            "status",
            "reason",
            "degradation_before",
            "degradation_after",
            "estimated_gain",
        } <= set(tool_report)
        assert {"geometry", "photometric", "content", "total"} <= set(
            tool_report["degradation_before"]
        )
    assert len(record["step_costs"]) == record["steps_used"]

    metrics = read_jsonl(output / "metrics.jsonl")
    assert metrics[0]["iteration"] == 1
    assert metrics[0]["mean_steps"] == 2.0

    eval_output = tmp_path / "baseline_eval"
    result = run_pyxis(
        "evaluate",
        "--manifest",
        manifest,
        "--prepared",
        prepared,
        "--split",
        "train",
        "--policy",
        "checkpoint",
        "--checkpoint",
        output / "checkpoint_latest.pt",
        "--reward-mode",
        "paired",
        "--max-steps",
        "2",
        "--preview-size",
        "16",
        "--output",
        eval_output,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((eval_output / "report.json").read_text(encoding="utf-8"))
    assert report["config"]["checkpoint_format"] == "pyxis-policy-v1"
    assert report["policies"][0]["name"] == "greedy"


def test_train_ppo_trajectories_record_tool_reports_and_step_costs(tmp_path):
    manifest, prepared = make_paired_dataset(tmp_path)
    output = tmp_path / "ppo_tool_reports"

    result = run_pyxis(
        *train_args(
            manifest,
            prepared,
            output,
            extra=("--reward-mode", "paired", "--seed", "6", "--iterations", "1"),
        )
    )

    assert result.returncode == 0, result.stderr
    record = read_jsonl(output / "trajectories.jsonl")[0]
    assert len(record["tool_reports"]) == record["steps_used"]
    assert all(
        item["reason"] and item["action"] for item in record["tool_reports"]
    )
    assert record["step_costs"] == [0.25, 0.25]
