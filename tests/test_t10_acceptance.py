"""Acceptance and end-to-end regression tests for T10 (issue #12).

The acceptance report runs the real CLI on a six-family mixed synthetic PDF
with the built-in default configuration (no ``--config``) and summarises the
release criteria:

* 1:1 page count and log line count == page count;
* isometric deviation within tolerance on >= 95% of pages;
* deformation-class classification accuracy >= 95%;
* rectification quality score after > before on every page;
* complete per-page log schema (the v1 per-page JSONL log schema, spec issue #2);
* sample-PDF manual spot-check record (or TODO when no sample is available).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from pdf_helpers import read_log

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

FAMILIES = (
    "similarity",
    "homography",
    "cylinder",
    "cone",
    "general_developable",
    "crease",
)
EXPECTED_CLASS = {
    "similarity": "flat",
    "homography": "flat",
    "cylinder": "smoothly_curved",
    "cone": "smoothly_curved",
    "general_developable": "smoothly_curved",
    "crease": "creased",
}
MODEL_NAMES = ("cylinder", "cone", "general_developable")
REQUIRED_LOG_FIELDS = (
    "page_index",
    "flags",
    "deformation_class",
    "confidence",
    "surface_model",
    "model_residuals",
    "shape_cues_used",
    "cue_sufficiency",
    "cues",
    "features",
    "text_line_residual_before",
    "text_line_residual_after",
    "vertical_stroke_straightness",
    "boundary_quad_residual",
    "boundary_rectangularity",
    "quality_score",
    "quality_score_before",
    "quality_score_after",
    "isometric_deviation",
    "crease_line",
    "color_type",
    "photometric_flags",
    "stages",
    "error",
    "processing_time_ms",
)
TARGET_ISO_RATIO = 0.95
TARGET_CLASS_ACCURACY = 0.95
ISO_TOLERANCE = 0.002


def _flat_truth_deviation(record, truth_page):
    """Independent truth deviation for a planar (quad) rectification.

    Maps the truth deformation-field image points through the logged quad ->
    output-rectangle homography and compares with the truth source grid; RMS is
    normalised by the output diagonal (same normalisation as the curved
    ``isometric_deviation``).
    """
    field = truth_page["deformation_field"]
    gx = np.asarray(field["grid_x"], dtype=float)
    gy = np.asarray(field["grid_y"], dtype=float)
    gu = np.asarray(field["grid_u"], dtype=float)
    gv = np.asarray(field["grid_v"], dtype=float)
    U, V = np.meshgrid(gu, gv)
    W = float(record["image_width_px"])
    H = float(record["image_height_px"])
    tw = float(truth_page["width_px"])
    th = float(truth_page["height_px"])
    quad = np.asarray(record["stages"]["geometry"]["quad"], dtype=float)
    dst = np.asarray([[0, 0], [W, 0], [W, H], [0, H]], dtype=float)
    A = []
    b = []
    for (x, y), (u, v) in zip(quad, dst):
        A.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        b.append(u)
        A.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        b.append(v)
    h = np.linalg.solve(np.asarray(A), np.asarray(b))
    m = np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]])
    den = m[2, 0] * gx + m[2, 1] * gy + m[2, 2]
    ou = (m[0, 0] * gx + m[0, 1] * gy + m[0, 2]) / den
    ov = (m[1, 0] * gx + m[1, 1] * gy + m[1, 2]) / den
    err = np.hypot(ou - U * (W / tw), ov - V * (H / th))
    return float(np.sqrt(np.mean(err**2)) / math.hypot(W, H))


def _assert_page_1to1(workdir):
    in_doc = pymupdf.open(str(workdir / "synth.pdf"))
    out_doc = pymupdf.open(str(workdir / "rectified.pdf"))
    try:
        assert len(in_doc) == len(out_doc) == 18
    finally:
        in_doc.close()
        out_doc.close()


def _verify_report_against_artifacts(workdir, report, pages):
    """Independently check the report numbers against log/truth/PDFs."""
    log_records = read_log(workdir / "log.jsonl")
    truth = json.loads((workdir / "synth.truth.json").read_text(encoding="utf-8"))
    assert len(log_records) == len(truth["pages"]) == pages
    assert len(report["pages"]) == pages

    iso_within = 0
    class_correct = 0
    improved = 0
    complete = 0
    for i, (rec, tp, rp) in enumerate(
        zip(log_records, truth["pages"], report["pages"])
    ):
        assert rec["page_index"] == i == rp["page_index"] == tp["page_index"]
        expected = EXPECTED_CLASS[tp["family"]]
        assert rec["deformation_class"] == expected
        assert rp["truth_family"] == tp["family"]
        assert rp["expected_class"] == expected
        assert rp["predicted_class"] == expected
        assert rp["classification_correct"] is True
        class_correct += 1

        for key in REQUIRED_LOG_FIELDS:
            assert key in rec, f"page {i}: missing log field {key}"
        assert rp["log_complete"] is True
        assert rp["log_errors"] == []
        complete += 1

        # Quality improves on every page.
        qb = rec["quality_score_before"]
        qa = rec["quality_score_after"]
        assert isinstance(qb, (int, float)) and isinstance(qa, (int, float))
        assert qa > qb, f"page {i} ({tp['family']}): {qa} <= {qb}"
        assert rec["quality_score"] == qa
        assert rp["quality_improved"] is True
        improver = qa - qb
        assert rp["quality_delta"] == pytest.approx(improver)
        improved += 1

        # Isometric deviation within tolerance against truth.
        cls = rec["deformation_class"]
        if cls in ("smoothly_curved", "creased"):
            dev = rec["isometric_deviation"]
            assert isinstance(dev, (int, float)) and not isinstance(dev, bool)
            assert math.isfinite(dev) and 0.0 <= dev <= ISO_TOLERANCE, (
                f"page {i} ({tp['family']}): dev {dev}"
            )
            assert rp["isometric_source"] == "logged"
            assert rp["isometric_deviation"] == pytest.approx(float(dev))
            # Optional: logged truth_deviation agrees with the normalised value.
            truth_dev = rec["stages"]["geometry"].get("truth_deviation")
            assert truth_dev is not None
            assert float(truth_dev["normalized"]) == pytest.approx(float(dev), rel=1e-6)
        else:
            assert cls == "flat"
            dev = _flat_truth_deviation(rec, tp)
            assert dev <= ISO_TOLERANCE, f"page {i} ({tp['family']}): dev {dev}"
            assert rp["isometric_source"] == "truth_quad"
            assert rp["isometric_deviation"] == pytest.approx(dev, rel=1e-9)
        assert rp["isometric_within_tolerance"] is True
        assert rp["isometric_tolerance"] == pytest.approx(ISO_TOLERANCE)
        iso_within += 1

        # Class-conditional schema fields.
        if cls == "smoothly_curved":
            assert rec["surface_model"] in MODEL_NAMES
            residuals = rec["model_residuals"]
            for model in MODEL_NAMES:
                assert model in residuals
                assert isinstance(residuals[model], (int, float))
                assert math.isfinite(float(residuals[model]))
        elif cls == "flat":
            assert rec["surface_model"] is None
        if cls == "creased":
            # Surface models are logged per block for creased pages.
            assert rec["surface_model"] is None
            assert rec["stages"]["geometry"]["surface_model"] is None
            residuals = rec["model_residuals"]
            assert isinstance(residuals, dict)
            for value in residuals.values():
                assert isinstance(value, (int, float))
                assert math.isfinite(float(value))
            cl = rec["crease_line"]
            assert isinstance(cl, dict)
            assert len(cl["blocks"]) == 2
            for key in ("point", "direction", "x_at_mid", "blocks"):
                assert key in cl
            for block in cl["blocks"]:
                assert block["surface_model"] in (None,) + MODEL_NAMES, block
                if block["deformation_class"] == "smoothly_curved":
                    assert block["surface_model"] in MODEL_NAMES, block
            assert rec["boundary_quad_residual"] is not None
            assert rec["boundary_rectangularity"] is not None
            assert 0.0 <= float(rec["boundary_rectangularity"]) <= 1.0
            assert rec["stages"]["geometry"]["method"] == "crease_split_unroll"
        else:
            assert rec["crease_line"] is None
        for key in ("classify", "geometry", "cues_before", "cues_after", "photometric"):
            assert key in rec["stages"], (i, key)
        assert rec["stages"]["classify"]["deformation_class"] == cls
        assert isinstance(rec["processing_time_ms"], (int, float))
        assert rec["processing_time_ms"] >= 0.0
        assert rec["error"] is None
        assert rec["color_type"] in ("monochrome", "color")
        assert isinstance(rec["photometric_flags"], list)
        assert isinstance(rec["flags"], list)

    acc = report["acceptance"]
    assert acc["page_count"]["input"] == pages
    assert acc["page_count"]["output"] == pages
    assert acc["page_count"]["log_lines"] == pages
    assert acc["page_count"]["page_index_in_order"] is True
    assert acc["isometric_deviation"]["within"] == iso_within
    assert acc["isometric_deviation"]["total"] == pages
    assert acc["isometric_deviation"]["ratio"] == pytest.approx(
        iso_within / pages
    )
    assert acc["classification"]["correct"] == class_correct
    assert acc["classification"]["accuracy"] == pytest.approx(class_correct / pages)
    assert acc["quality"]["improved"] == improved
    assert acc["quality"]["ratio"] == pytest.approx(improved / pages)
    assert acc["log_completeness"]["complete_pages"] == complete
    assert acc["log_completeness"]["ratio"] == pytest.approx(complete / pages)


# ---------------------------------------------------------------------------
# Acceptance report CLI (default configuration, no --config)
# ---------------------------------------------------------------------------


def test_acceptance_report_default_config_passes(tmp_path, run_cli):
    workdir = tmp_path / "acc"
    result = run_cli(
        "acceptance", "--workdir", workdir, "--pages", "18", "--seed", "0"
    )
    assert result.returncode == 0, result.stdout + result.stderr

    report_path = workdir / "acceptance_report.json"
    markdown_path = workdir / "acceptance_report.md"
    assert report_path.is_file()
    assert markdown_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["kind"] == "cassiopeia-acceptance-report"
    assert report["parameters"]["pages"] == 18
    assert report["parameters"]["seed"] == 0
    assert report["parameters"]["families"] == list(FAMILIES)
    assert report["artifacts"]["input"] == "synth.pdf"
    assert report["artifacts"]["output"] == "rectified.pdf"
    assert report["artifacts"]["log"] == "log.jsonl"
    assert report["artifacts"]["truth"] == "synth.truth.json"

    acc = report["acceptance"]
    assert acc["passed"] is True, json.dumps(acc, indent=2)
    assert set(acc["criteria"].values()) == {True}
    assert acc["page_count"]["input"] == acc["page_count"]["output"] == 18
    assert acc["page_count"]["log_lines"] == 18
    assert acc["page_count"]["passed"] is True
    assert acc["page_count"]["page_index_in_order"] is True
    assert acc["isometric_deviation"]["target_ratio"] == pytest.approx(
        TARGET_ISO_RATIO
    )
    assert acc["isometric_deviation"]["ratio"] >= TARGET_ISO_RATIO
    assert acc["isometric_deviation"]["passed"] is True
    assert acc["classification"]["target_accuracy"] == pytest.approx(
        TARGET_CLASS_ACCURACY
    )
    assert acc["classification"]["accuracy"] >= TARGET_CLASS_ACCURACY
    assert acc["classification"]["passed"] is True
    assert acc["quality"]["target_ratio"] == pytest.approx(1.0)
    assert acc["quality"]["ratio"] == pytest.approx(1.0)
    assert acc["quality"]["passed"] is True
    assert acc["log_completeness"]["ratio"] == pytest.approx(1.0)
    assert acc["log_completeness"]["passed"] is True

    # Per-family breakdown: six families x 3 pages each, all clean.
    assert set(report["per_family"]) == set(FAMILIES)
    for family in FAMILIES:
        pf = report["per_family"][family]
        assert pf["pages"] == 3
        assert pf["classification_accuracy"] == pytest.approx(1.0)
        assert pf["isometric_within_ratio"] == pytest.approx(1.0)
        assert pf["quality_improved_ratio"] == pytest.approx(1.0)
        assert pf["classification_correct"] == 3
        assert pf["isometric_within"] == 3
        assert pf["quality_improved"] == 3
        assert pf["mean_isometric_deviation"] <= ISO_TOLERANCE
    assert report["per_family"]["similarity"]["expected_class"] == "flat"
    assert report["per_family"]["crease"]["expected_class"] == "creased"

    # No sample PDF supplied -> recorded as TODO.
    sample = report["sample_check"]
    assert sample["provided"] is False
    assert sample["status"] == "todo"
    assert sample["target_pages"] == 20
    assert "sample" in sample["todo"].lower()
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "TODO" in markdown
    assert "sample" in markdown.lower()
    assert "0.95" in markdown or "95" in markdown

    _assert_page_1to1(workdir)
    _verify_report_against_artifacts(workdir, report, pages=18)

    # Deterministic analysis for the same artifacts/seed.
    from cassiopeia.acceptance import build_acceptance_report
    from cassiopeia.config import ConfigLoader

    kwargs = {
        "input_pdf": workdir / "synth.pdf",
        "output_pdf": workdir / "rectified.pdf",
        "log_path": workdir / "log.jsonl",
        "truth_path": workdir / "synth.truth.json",
        "config": ConfigLoader.load(),
    }
    first = build_acceptance_report(**kwargs)
    second = build_acceptance_report(**kwargs)
    assert first == second == report


def test_acceptance_module_entry_records_sample_spot_check(tmp_path, run_cli):
    """``python -m cassiopeia.acceptance`` records a sample PDF spot-check."""
    import copy
    import os
    import subprocess
    import sys

    sample_pdf = tmp_path / "sample.pdf"
    sample_truth = tmp_path / "sample.truth.json"
    synth = run_cli(
        "synth",
        "--family",
        "all",
        "--pages",
        "24",
        "--seed",
        "5",
        "-o",
        sample_pdf,
        "--truth",
        sample_truth,
    )
    assert synth.returncode == 0, synth.stdout + synth.stderr

    workdir = tmp_path / "acceptance_sample"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cassiopeia.acceptance",
            "--workdir",
            str(workdir),
            "--pages",
            "6",
            "--seed",
            "0",
            "--sample",
            str(sample_pdf),
        ],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads((workdir / "acceptance_report.json").read_text())

    sample = report["sample_check"]
    assert sample["provided"] is True
    assert sample["status"] == "pending_manual_spot_check"
    assert sample["path"] == "sample.pdf"
    assert sample["page_count"] == 24
    assert sample["target_pages"] == 20
    assert len(sample["sampled_pages"]) == 20
    assert sample["sampled_pages"] == sorted(set(sample["sampled_pages"]))
    assert sample["sampled_pages"][0] == 0
    assert sample["sampled_pages"][-1] == 23
    assert all(0 <= index < 24 for index in sample["sampled_pages"])
    assert [item["page_index"] for item in sample["checklist"]] == sample["sampled_pages"]
    for item in sample["checklist"]:
        for field in ("text_stretched", "lines_still_curved", "page_cropped", "notes"):
            assert field in item and item[field] is None
    markdown = (workdir / "acceptance_report.md").read_text(encoding="utf-8")
    assert "sample.pdf" in markdown
    assert "pending_manual_spot_check" in markdown

    # Log-schema validator: complete records pass; missing/inconsistent
    # class-conditional fields are reported.
    from cassiopeia.acceptance import validate_log_record

    records = read_log(workdir / "log.jsonl")
    assert len(records) == 6
    for record in records:
        assert validate_log_record(record, truth_available=True) == []
    flat = copy.deepcopy(records[0])
    curved = copy.deepcopy(records[2])
    creased = copy.deepcopy(records[5])
    assert flat["deformation_class"] == "flat"
    assert curved["deformation_class"] == "smoothly_curved"
    assert creased["deformation_class"] == "creased"

    broken = copy.deepcopy(flat)
    del broken["processing_time_ms"]
    assert any("processing_time_ms" in err for err in validate_log_record(broken))

    broken = copy.deepcopy(curved)
    del broken["isometric_deviation"]
    assert any(
        "isometric_deviation" in err
        for err in validate_log_record(broken, truth_available=True)
    )

    broken = copy.deepcopy(curved)
    broken["surface_model"] = None
    assert any(
        "surface_model" in err for err in validate_log_record(broken)
    )

    broken = copy.deepcopy(curved)
    broken["model_residuals"] = {"cylinder": 0.1}
    assert any(
        "model_residuals" in err for err in validate_log_record(broken)
    )

    broken = copy.deepcopy(creased)
    broken["crease_line"] = None
    assert any("crease_line" in err for err in validate_log_record(broken))

    broken = copy.deepcopy(creased)
    broken["surface_model"] = "general_developable"
    assert any(
        "surface_model" in err for err in validate_log_record(broken)
    )

    broken = copy.deepcopy(flat)
    broken["quality_score"] = 0.5
    assert any(
        "quality_score" in err for err in validate_log_record(broken)
    )

    broken = copy.deepcopy(flat)
    broken["flags"] = ["not_a_real_flag"]
    assert any("flags" in err for err in validate_log_record(broken))

    broken = copy.deepcopy(flat)
    del broken["stages"]["photometric"]
    assert any(
        "photometric" in err
        for err in validate_log_record(broken, photometric_enabled=True)
    )


# ---------------------------------------------------------------------------
# Robustness across seeds (mixed six-family set, default configuration)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 2, 5, 11])
def test_mixed_families_default_config_robust_to_multiple_seeds(
    tmp_path, run_cli, seed
):
    workdir = tmp_path / f"acc_seed_{seed}"
    result = run_cli(
        "acceptance", "--workdir", workdir, "--pages", "18", "--seed", str(seed)
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((workdir / "acceptance_report.json").read_text())

    acc = report["acceptance"]
    assert acc["passed"] is True, json.dumps(acc, indent=2)
    assert acc["page_count"]["passed"] is True
    assert acc["page_count"]["input"] == acc["page_count"]["output"] == 18
    assert acc["page_count"]["log_lines"] == 18
    assert acc["page_count"]["page_index_in_order"] is True
    assert acc["isometric_deviation"]["passed"] is True
    assert acc["isometric_deviation"]["ratio"] >= TARGET_ISO_RATIO
    assert acc["classification"]["passed"] is True
    assert acc["classification"]["accuracy"] >= TARGET_CLASS_ACCURACY
    assert acc["quality"]["passed"] is True
    assert acc["quality"]["ratio"] == pytest.approx(1.0)
    assert acc["log_completeness"]["passed"] is True
    assert acc["log_completeness"]["ratio"] == pytest.approx(1.0)
    assert len(report["pages"]) == 18
    _assert_page_1to1(workdir)
    _verify_report_against_artifacts(workdir, report, pages=18)
