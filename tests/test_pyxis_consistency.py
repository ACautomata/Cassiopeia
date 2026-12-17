"""Behavior tests for consistency validation, dual-mode experiments and packaging.

These tests exercise only the `pyxis` CLI seam. Fixtures are tiny controlled
pages (generated locally, CC0) so no copyrighted data is downloaded or stored.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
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
        timeout=300,
    )


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_controlled_dataset(root, specs, *, unpaired=False, mismatched_reference=False):
    """Write a tiny controlled manifest with explicit per-page splits/groups."""
    out = Path(root)
    entries = []
    for index, spec in enumerate(specs):
        generated_dir = out / f"generated-{index}"
        result = run_pyxis(
            "synthetic",
            "--output",
            generated_dir,
            "--count",
            1,
            "--seed",
            int(spec.get("seed", index + 1)),
            "--content",
            spec.get("content", "text"),
            "--geometry",
            spec.get("geometry", "homography"),
            "--photometric",
            spec.get("photometric", "none"),
            "--width",
            int(spec.get("width", WIDTH)),
            "--height",
            int(spec.get("height", HEIGHT)),
        )
        assert result.returncode == 0, result.stderr
        generated_manifest = json.loads(
            (generated_dir / "manifest.json").read_text(encoding="utf-8")
        )
        generated_entry = generated_manifest["entries"][0]
        page_image = np.asarray(
            Image.open(generated_dir / generated_entry["path"]).convert("RGB")
        )
        page_source = np.asarray(
            Image.open(generated_dir / generated_entry["reference_path"]).convert(
                "RGB"
            )
        )
        image_rel = f"images/page-{index}.png"
        image_path = out / image_rel
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(page_image, mode="RGB").save(image_path)
        entry = {
            "id": spec.get("id", f"controlled-{index}"),
            "kind": "unpaired" if unpaired else "paired",
            "source": "Pyxis controlled test fixture (locally generated page)",
            "download_channel": "local generation",
            "license": "CC0-1.0",
            "terms": "https://creativecommons.org/publicdomain/zero/1.0/",
            "license_status": "verified",
            "checksum": sha256(image_path),
            "group": spec["group"],
            "path": image_rel,
            "usage": "train",
            "split": spec["split"],
        }
        if not unpaired:
            reference_rel = f"references/page-{index}.png"
            reference_path = out / reference_rel
            reference_path.parent.mkdir(parents=True, exist_ok=True)
            if mismatched_reference:
                rng = np.random.default_rng(9000 + index)
                reference_rgb = rng.integers(
                    0, 256, size=page_source.shape, dtype=np.uint8
                )
            else:
                reference_rgb = page_source
            Image.fromarray(reference_rgb, mode="RGB").save(reference_path)
            entry["reference_path"] = reference_rel
            entry["reference_checksum"] = sha256(reference_path)
        entries.append(entry)
    manifest = out / "manifest.json"
    manifest.write_text(
        json.dumps({"version": 1, "entries": entries}, indent=2), encoding="utf-8"
    )
    return manifest


def prepare(manifest, output):
    result = run_pyxis("prepare", "--manifest", manifest, "--output", output)
    assert result.returncode == 0, result.stderr
    return output


@pytest.fixture(scope="module")
def frozen_paired(tmp_path_factory):
    root = tmp_path_factory.mktemp("consistency_data")
    manifest = write_controlled_dataset(
        root / "data",
        [
            {"id": "frozen-a0", "group": "controlled-group-a", "split": "test", "seed": 11},
            {"id": "frozen-a1", "group": "controlled-group-a", "split": "test", "seed": 12},
            {"id": "frozen-b0", "group": "controlled-group-b", "split": "test", "seed": 13},
        ],
    )
    prepared = prepare(manifest, root / "prepared")
    return manifest, prepared


@pytest.fixture(scope="module")
def experiment_datasets(tmp_path_factory):
    root = tmp_path_factory.mktemp("experiment_data")
    paired_manifest = write_controlled_dataset(
        root / "paired",
        [
            {"id": "paired-train", "group": "paired-train-group", "split": "train", "seed": 21},
            {"id": "paired-val", "group": "paired-val-group", "split": "val", "seed": 22},
        ],
    )
    paired_prepared = prepare(paired_manifest, root / "paired_prepared")

    unpaired_manifest = write_controlled_dataset(
        root / "unpaired",
        [
            {"id": "unpaired-train", "group": "unpaired-train-group", "split": "train", "seed": 31},
            {"id": "unpaired-val", "group": "unpaired-val-group", "split": "val", "seed": 32},
        ],
        unpaired=True,
    )
    unpaired_prepared = prepare(unpaired_manifest, root / "unpaired_prepared")

    consistency_manifest = write_controlled_dataset(
        root / "consistency",
        [
            {"id": "consistency-a0", "group": "consistency-group-a", "split": "test", "seed": 41},
            {"id": "consistency-a1", "group": "consistency-group-a", "split": "test", "seed": 42},
            {"id": "consistency-b0", "group": "consistency-group-b", "split": "test", "seed": 43},
        ],
    )
    consistency_prepared = prepare(consistency_manifest, root / "consistency_prepared")
    return {
        "paired_manifest": paired_manifest,
        "paired_prepared": paired_prepared,
        "unpaired_manifest": unpaired_manifest,
        "unpaired_prepared": unpaired_prepared,
        "consistency_manifest": consistency_manifest,
        "consistency_prepared": consistency_prepared,
    }


def consistency_args(manifest, prepared, output, **overrides):
    options = {
        "manifest": manifest,
        "prepared": prepared,
        "split": "test",
        "max-steps": 3,
        "preview-size": 32,
        "seed": 0,
        "output": output,
    }
    options.update(overrides)
    args = ["consistency"]
    for key, value in options.items():
        if value is None:
            continue
        args.extend([f"--{key}", value])
    return args


# ---------------------------------------------------------------------------
# Slice 1: consistency report on frozen paired pages
# ---------------------------------------------------------------------------


def test_consistency_reports_groups_correlations_failures_and_proxy_role(
    frozen_paired, tmp_path
):
    manifest, prepared = frozen_paired
    output = tmp_path / "consistency"

    result = run_pyxis(*consistency_args(manifest, prepared, output))

    assert result.returncode == 0, result.stderr
    assert (output / "report.json").is_file()
    assert (output / "report.md").is_file()

    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["version"] == 1
    assert report["config"]["split"] == "test"

    summary = report["summary"]
    assert summary["num_pages"] == 3
    assert summary["num_groups"] == 2
    assert summary["num_candidates_per_page"] >= 5
    assert summary["num_observations"] == summary["num_pages"] * summary["num_candidates_per_page"]
    assert "spearman_rank_correlation" in summary
    assert "kendall_tau" in summary
    assert "mean_abs_difference" in summary
    assert "mean_per_page_spearman" in summary
    assert summary["unpaired_metric_role"] == "proxy"
    assert summary["paired_metric_role"] == "ground_truth"
    assert summary["verdict"] in {"consistent", "inconsistent", "insufficient_data"}
    assert "proxy" in summary["note"].lower()
    assert "not" in summary["note"].lower()
    assert summary["quality_claim"] == "unpaired_reward_is_a_proxy_not_true_restoration_quality"

    groups = {group["group"]: group for group in report["groups"]}
    assert set(groups) == {"controlled-group-a", "controlled-group-b"}
    assert groups["controlled-group-a"]["num_pages"] == 2
    assert groups["controlled-group-b"]["num_pages"] == 1
    for group in groups.values():
        assert group["num_observations"] == group["num_pages"] * group["num_candidates"]
        assert "spearman_rank_correlation" in group
        assert "kendall_tau" in group
        assert "direction_disagreement_count" in group

    assert isinstance(report["failure_cases"], list)
    for failure in report["failure_cases"]:
        assert {"type", "sample_id", "group"} <= set(failure)

    assert len(report["per_page"]) == 3
    for page in report["per_page"]:
        assert page["frozen"] is True
        assert page["sample_id"].startswith("frozen-")
        candidates = {item["candidate"]: item for item in page["candidates"]}
        assert {"original", "action:flat", "policy:fixed_order", "policy:greedy", "policy:random"} <= set(candidates)
        for item in candidates.values():
            assert "paired_quality_gain" in item
            assert "unpaired_quality_gain" in item
        assert "spearman_rank_correlation" in page
        assert "top_paired_candidate" in page
        assert "top_unpaired_candidate" in page

    markdown = (output / "report.md").read_text(encoding="utf-8")
    assert "proxy" in markdown.lower()
    assert "ground truth" in markdown.lower() or "ground-truth" in markdown.lower()
    assert "Failure cases" in markdown
    assert "Group" in markdown
    assert "mean per-page spearman" in markdown.lower()
    if summary["rank_inversion_count"]:
        assert any(
            failure["type"] == "rank_inversion"
            for failure in report["failure_cases"]
        )


def test_consistency_is_deterministic_for_fixed_seed(frozen_paired, tmp_path):
    manifest, prepared = frozen_paired
    first = tmp_path / "first"
    second = tmp_path / "second"

    result_a = run_pyxis(*consistency_args(manifest, prepared, first))
    result_b = run_pyxis(*consistency_args(manifest, prepared, second))

    assert result_a.returncode == 0, result_a.stderr
    assert result_b.returncode == 0, result_b.stderr
    report_a = json.loads((first / "report.json").read_text(encoding="utf-8"))
    report_b = json.loads((second / "report.json").read_text(encoding="utf-8"))
    assert report_a["summary"] == report_b["summary"]
    assert report_a["groups"] == report_b["groups"]
    assert report_a["per_page"] == report_b["per_page"]


@pytest.fixture(scope="module")
def mismatched_reference_paired(tmp_path_factory):
    root = tmp_path_factory.mktemp("inconsistent_data")
    manifest = write_controlled_dataset(
        root / "data",
        [
            {
                "id": "mismatch-a",
                "group": "mismatch-group-a",
                "split": "test",
                "seed": 51,
                "width": 320,
                "height": 420,
            },
            {
                "id": "mismatch-b",
                "group": "mismatch-group-b",
                "split": "test",
                "seed": 52,
                "width": 320,
                "height": 420,
            },
        ],
        mismatched_reference=True,
    )
    prepared = prepare(manifest, root / "prepared")
    return manifest, prepared


def test_consistency_inconsistent_verdict_warns_and_never_calls_proxy_true_quality(
    mismatched_reference_paired, tmp_path
):
    manifest, prepared = mismatched_reference_paired
    output = tmp_path / "inconsistent"

    result = run_pyxis(*consistency_args(manifest, prepared, output))

    assert result.returncode == 0, result.stderr
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    summary = report["summary"]
    assert summary["verdict"] == "inconsistent"
    assert summary["unpaired_metric_role"] == "proxy"
    assert summary["paired_metric_role"] == "ground_truth"
    assert summary["warning"] is not None
    assert "do not interpret" in summary["warning"].lower()
    assert "true restoration quality" in summary["warning"].lower()
    assert "not ground truth" in report["metric_definitions"]["unpaired_quality_gain"].lower()
    assert summary["rank_inversion_count"] >= 0
    if summary["rank_inversion_count"]:
        assert any(
            failure["type"] == "rank_inversion" for failure in report["failure_cases"]
        )
    assert (
        summary["mean_per_page_spearman"] is None
        or summary["mean_per_page_spearman"] < 0.5
    )
    markdown = (output / "report.md").read_text(encoding="utf-8")
    assert "mean per-page spearman" in markdown.lower()
    assert "Warning" in markdown
    assert "do not interpret" in markdown.lower()


def test_consistency_rejects_non_frozen_or_unpaired_split_and_git_output(
    experiment_datasets, tmp_path
):
    paired_manifest = experiment_datasets["paired_manifest"]
    paired_prepared = experiment_datasets["paired_prepared"]
    output = tmp_path / "not_frozen"
    result = run_pyxis(
        *consistency_args(paired_manifest, paired_prepared, output, split="train")
    )
    assert result.returncode != 0
    assert "frozen" in result.stderr.lower()
    assert not (output / "report.json").exists()

    unpaired_manifest = experiment_datasets["unpaired_manifest"]
    unpaired_prepared = experiment_datasets["unpaired_prepared"]
    unpaired_output = tmp_path / "unpaired_not_paired"
    result = run_pyxis(
        *consistency_args(unpaired_manifest, unpaired_prepared, unpaired_output, split="val")
    )
    assert result.returncode != 0
    assert "paired" in result.stderr.lower() or "frozen" in result.stderr.lower()
    assert not (unpaired_output / "report.json").exists()

    forbidden = REPO_ROOT / "consistency_forbidden_output"
    try:
        result = run_pyxis(
            *consistency_args(
                experiment_datasets["consistency_manifest"],
                experiment_datasets["consistency_prepared"],
                forbidden,
            )
        )
        assert result.returncode != 0
        assert "git" in result.stderr.lower()
        assert not (forbidden / "report.json").exists()
    finally:
        if forbidden.exists():
            shutil.rmtree(forbidden)


# ---------------------------------------------------------------------------
# Slice 2: dual-mode experiment closure
# ---------------------------------------------------------------------------


def experiment_args(data, output, **overrides):
    options = {
        "paired-manifest": data["paired_manifest"],
        "paired-prepared": data["paired_prepared"],
        "unpaired-manifest": data["unpaired_manifest"],
        "unpaired-prepared": data["unpaired_prepared"],
        "consistency-manifest": data["consistency_manifest"],
        "consistency-prepared": data["consistency_prepared"],
        "output": output,
        "seed": 5,
        "iterations": 1,
        "max-steps": 2,
        "preview-size": 16,
        "hidden-dim": 8,
        "pages-per-iteration": 1,
        "update-epochs": 1,
        "step-cost": 0.25,
        "eval-split": "val",
        "consistency-split": "test",
        "smoke": None,
    }
    options.update(overrides)
    args = ["experiment"]
    for key, value in options.items():
        if value is None:
            continue
        if key == "smoke":
            args.append("--smoke")
        else:
            args.extend([f"--{key}", value])
    return args


def test_experiment_runs_both_reward_modes_and_writes_artifact_references(
    experiment_datasets, tmp_path
):
    output = tmp_path / "experiment"

    result = run_pyxis(*experiment_args(experiment_datasets, output, smoke=True))

    assert result.returncode == 0, result.stderr
    assert (output / "experiment.json").is_file()
    assert (output / "experiment.md").is_file()
    report = json.loads((output / "experiment.json").read_text(encoding="utf-8"))
    assert report["version"] == 1
    assert set(report["modes"]) == {"paired", "unpaired"}

    for mode in ("paired", "unpaired"):
        entry = report["modes"][mode]
        assert entry["reward_mode"] == mode
        assert entry["reward_mode_role"] == (
            "ground_truth" if mode == "paired" else "proxy"
        )
        for key in (
            "config_path",
            "metrics_path",
            "train_report_path",
            "evaluation_report_path",
            "evaluation_markdown_path",
        ):
            assert Path(entry[key]).is_file(), key
        assert Path(entry["checkpoint"]["latest"]).is_file()
        assert Path(entry["checkpoint"]["best"]).is_file()
        reference = entry["checkpoint_reference"]
        assert reference["format"] == "pyxis-visual-ppo-v1"
        assert reference["sha256"] == sha256(entry["checkpoint"]["latest"])
        assert reference["path"] == entry["checkpoint"]["latest"]
        assert entry["reproducible_config"]["reward_mode"] == mode
        metrics = [
            json.loads(line)
            for line in Path(entry["metrics_path"]).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(metrics) == 1
        assert metrics[0]["iteration"] == 1
        eval_report = json.loads(
            Path(entry["evaluation_report_path"]).read_text(encoding="utf-8")
        )
        assert eval_report["config"]["reward_mode"] == mode
        assert eval_report["config"]["policy"] == "checkpoint"
        assert eval_report["metric_roles"]["unpaired"] == "proxy"
        assert eval_report["metric_roles"]["paired"] == "ground_truth"

    consistency = report["consistency"]
    assert Path(consistency["report_json"]).is_file()
    assert Path(consistency["report_md"]).is_file()
    assert consistency["unpaired_metric_role"] == "proxy"
    assert consistency["verdict"] in {"consistent", "inconsistent", "insufficient_data"}
    assert report["smoke_run"] is True
    assert "does not claim convergence" in report["disclaimer"].lower()
    assert "proxy" in report["disclaimer"].lower()

    markdown = (output / "experiment.md").read_text(encoding="utf-8")
    assert "paired" in markdown.lower()
    assert "unpaired" in markdown.lower()
    assert "proxy" in markdown.lower()
    assert "checkpoint" in markdown.lower()


def test_experiment_fixed_seed_is_reproducible(experiment_datasets, tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"

    result_a = run_pyxis(*experiment_args(experiment_datasets, first))
    result_b = run_pyxis(*experiment_args(experiment_datasets, second))

    assert result_a.returncode == 0, result_a.stderr
    assert result_b.returncode == 0, result_b.stderr
    report_a = json.loads((first / "experiment.json").read_text(encoding="utf-8"))
    report_b = json.loads((second / "experiment.json").read_text(encoding="utf-8"))
    for mode in ("paired", "unpaired"):
        metrics_a = Path(report_a["modes"][mode]["metrics_path"]).read_text(encoding="utf-8")
        metrics_b = Path(report_b["modes"][mode]["metrics_path"]).read_text(encoding="utf-8")
        assert metrics_a == metrics_b
    assert report_a["consistency"]["summary"] == report_b["consistency"]["summary"]


# ---------------------------------------------------------------------------
# Slice 3: release packaging excludes large artifacts and keeps references
# ---------------------------------------------------------------------------


def test_package_bundles_records_excludes_checkpoints_and_samples(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "consistency").mkdir(parents=True)
    (run_dir / "config.json").write_text('{"seed": 1}\n', encoding="utf-8")
    (run_dir / "metrics.jsonl").write_text('{"iteration": 1}\n', encoding="utf-8")
    (run_dir / "report.json").write_text('{"ok": true}\n', encoding="utf-8")
    (run_dir / "consistency" / "report.json").write_text('{"verdict": "consistent"}\n', encoding="utf-8")
    (run_dir / "checkpoint_latest.pt").write_bytes(b"fake-checkpoint-bytes")
    (run_dir / "sample.png").write_bytes(b"fake-image-bytes")
    archive = tmp_path / "release" / "pyxis-experiment.tar.gz"

    result = run_pyxis("package", "--runs", run_dir, "--output", archive)

    assert result.returncode == 0, result.stderr
    assert archive.is_file()
    with tarfile.open(archive, "r:gz") as tar:
        names = set(tar.getnames())
        assert "manifest.json" in names
        assert "run/config.json" in names
        assert "run/metrics.jsonl" in names
        assert "run/report.json" in names
        assert "run/consistency/report.json" in names
        assert not any(name.endswith(".pt") for name in names)
        assert not any(name.endswith(".png") for name in names)
        manifest = json.loads(tar.extractfile("manifest.json").read().decode("utf-8"))

    assert manifest["version"] == 1
    included = {item["path"]: item for item in manifest["included"]}
    assert "run/report.json" in included
    assert included["run/report.json"]["sha256"] == sha256(run_dir / "report.json")
    excluded = {item["path"]: item for item in manifest["excluded"]}
    assert "run/checkpoint_latest.pt" in excluded
    assert excluded["run/checkpoint_latest.pt"]["sha256"] == sha256(
        run_dir / "checkpoint_latest.pt"
    )
    assert excluded["run/checkpoint_latest.pt"]["size_bytes"] == len(b"fake-checkpoint-bytes")
    assert excluded["run/checkpoint_latest.pt"]["kind"] == "checkpoint"
    assert excluded["run/sample.png"]["kind"] == "sample"


def test_package_refuses_output_inside_git_repository(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "report.json").write_text("{}\n", encoding="utf-8")
    forbidden = REPO_ROOT / "pyxis_release_forbidden.tar.gz"
    try:
        result = run_pyxis("package", "--runs", run_dir, "--output", forbidden)
        assert result.returncode != 0
        assert "git" in result.stderr.lower()
        assert not forbidden.exists()
    finally:
        if forbidden.exists():
            forbidden.unlink()
