"""Behaviour tests for T7 four-branch rule-based classifier and dispatch (issue #10)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pdf_helpers import add_raster_page, read_log, render_at_image_resolution, save_pdf

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

SEEDS = (0, 1, 2, 3)
PAGES_PER_SEED = 5
FEATURE_KEYS = (
    "boundary_quad_residual",
    "boundary_rectangularity",
    "text_line_curvature_mean",
    "text_line_curvature_abs_mean",
    "text_line_curvature_sign_consistency",
    "vertical_stroke_straightness",
    "cue_sufficiency",
    "ridge_present",
    "ridge_strength",
    "ridge_contrast",
    "ridge_support",
    "ridge_x",
    "curvature_sign_change",
    "curvature_left",
    "curvature_right",
    "sign_left",
    "sign_right",
    "boundary_found",
    "boundary_height_sag",
    "boundary_kink_residual",
)
CLASSES = ("flat", "smoothly_curved", "creased", "unclassified")
MODEL_NAMES = ("cylinder", "cone", "general_developable")


def _no_photometric_config(tmp_path, extra=""):
    path = tmp_path / "t7_no_photometric.toml"
    path.write_text("[photometric]\nenabled = false\n" + extra, encoding="utf-8")
    return path


def _synth(run_cli, tmp_path, family, pages, seed, content="text", name="synth"):
    pdf = tmp_path / f"{name}_s{seed}.pdf"
    truth = tmp_path / f"{name}_s{seed}.truth.json"
    result = run_cli(
        "synth",
        "--family",
        family,
        "--pages",
        str(pages),
        "--seed",
        str(seed),
        "--content",
        content,
        "-o",
        pdf,
        "--truth",
        truth,
    )
    assert result.returncode == 0, result.stderr
    return pdf, truth


def _rectify(run_cli, tmp_path, in_pdf, name="rectified", config=None):
    out_pdf = tmp_path / f"{name}.pdf"
    log = tmp_path / f"{name}.jsonl"
    args = ["rectify", in_pdf, "-o", out_pdf, "--log", log]
    if config is not None:
        args += ["--config", config]
    result = run_cli(*args)
    assert result.returncode == 0, result.stderr
    return out_pdf, read_log(log)


def _assert_numeric(value):
    assert isinstance(value, (int, float)) and not isinstance(value, bool)
    assert np.isfinite(value)


def _assert_classifier_log_fields(rec):
    assert rec["deformation_class"] in CLASSES, rec
    conf = rec["confidence"]
    _assert_numeric(conf)
    assert 0.0 <= conf <= 1.0
    assert isinstance(rec["features"], dict)
    for key in FEATURE_KEYS:
        assert key in rec["features"], f"missing feature {key}"
    assert isinstance(rec["features"]["ridge_present"], bool)
    assert isinstance(rec["features"]["cue_sufficiency"], bool)
    assert isinstance(rec["features"]["boundary_found"], bool)
    assert "classify" in rec["stages"]
    classify_stage = rec["stages"]["classify"]
    assert classify_stage["deformation_class"] == rec["deformation_class"]
    assert "flat_margin" in classify_stage
    assert "curved_score" in classify_stage
    assert "crease_candidate" in classify_stage


@pytest.mark.parametrize("family", ["similarity", "homography"])
def test_flat_families_classified_flat_at_least_95_percent(tmp_path, run_cli, family):
    classes = []
    for seed in SEEDS:
        pdf, _ = _synth(
            run_cli, tmp_path, family, PAGES_PER_SEED, seed, name=family
        )
        _, records = _rectify(
            run_cli,
            tmp_path,
            pdf,
            name=f"{family}_out_s{seed}",
            config=_no_photometric_config(tmp_path),
        )
        assert len(records) == PAGES_PER_SEED
        for rec in records:
            _assert_classifier_log_fields(rec)
            classes.append(rec["deformation_class"])
    total = len(classes)
    assert total == len(SEEDS) * PAGES_PER_SEED
    assert classes.count("flat") / total >= 0.95, classes


def test_cylinder_family_classified_smoothly_curved_at_least_95_percent(tmp_path, run_cli):
    classes = []
    for seed in SEEDS:
        pdf, _ = _synth(run_cli, tmp_path, "cylinder", PAGES_PER_SEED, seed, name="cyl")
        _, records = _rectify(
            run_cli,
            tmp_path,
            pdf,
            name=f"cyl_out_s{seed}",
            config=_no_photometric_config(tmp_path),
        )
        assert len(records) == PAGES_PER_SEED
        for rec in records:
            _assert_classifier_log_fields(rec)
            assert rec["surface_model"] == "cylinder"
            classes.append(rec["deformation_class"])
    total = len(classes)
    assert total == len(SEEDS) * PAGES_PER_SEED
    assert classes.count("smoothly_curved") / total >= 0.95, classes


def test_blank_curved_page_is_unclassified_homography_fallback_low_confidence(
    tmp_path, run_cli
):
    pdf, _ = _synth(run_cli, tmp_path, "cylinder", 3, seed=4, content="blank", name="blank")
    _, records = _rectify(
        run_cli, tmp_path, pdf, name="blank_out", config=_no_photometric_config(tmp_path)
    )
    assert len(records) == 3
    for rec in records:
        _assert_classifier_log_fields(rec)
        assert rec["cue_sufficiency"] is False
        assert rec["deformation_class"] == "unclassified", rec
        assert "low_confidence" in rec["flags"], rec
        assert "unfold_skipped" in rec["flags"], rec
        assert rec["confidence"] <= 0.49
        geom = rec["stages"]["geometry"]
        assert geom["boundary_found"] is True
        assert geom["method"] == "homography"
        assert rec["boundary_quad_residual"] is not None
        assert rec["boundary_rectangularity"] is not None


def test_blank_borderless_page_is_unclassified_passthrough_with_flags(tmp_path, run_cli):
    white = np.full((640, 480, 3), 250, dtype=np.uint8)
    in_pdf = tmp_path / "blank_borderless.pdf"
    save_pdf(in_pdf, lambda doc: add_raster_page(doc, white))
    out_pdf, records = _rectify(
        run_cli,
        tmp_path,
        in_pdf,
        name="blank_borderless_out",
    )
    assert len(records) == 1
    rec = records[0]
    _assert_classifier_log_fields(rec)
    assert rec["cue_sufficiency"] is False
    assert rec["deformation_class"] == "unclassified", rec
    assert "boundary_not_found" in rec["flags"], rec
    assert "low_confidence" in rec["flags"], rec
    assert rec["confidence"] <= 0.49
    assert rec["stages"]["geometry"]["boundary_found"] is False
    # Default config: passthrough pages skip photometric processing entirely.
    assert rec["color_type"] is None
    assert "photometric_skipped" in rec["photometric_flags"]
    assert rec["stages"]["photometric"].get("skipped") is True
    import pymupdf

    out_doc = pymupdf.open(str(out_pdf))
    restored = render_at_image_resolution(out_doc, 0, white)
    out_doc.close()
    assert np.array_equal(restored, white), "unclassified passthrough pixels changed"


def test_mixed_pdf_runs_one_to_one_and_logs_classifier_fields(tmp_path, run_cli):
    pdf, _ = _synth(run_cli, tmp_path, "all", 6, 3, name="mixed")
    out_pdf, records = _rectify(
        run_cli, tmp_path, pdf, name="mixed_out", config=_no_photometric_config(tmp_path)
    )
    import pymupdf

    out_doc = pymupdf.open(str(out_pdf))
    assert len(out_doc) == 6
    out_doc.close()
    assert len(records) == 6
    expected = [
        "flat",
        "flat",
        "smoothly_curved",
        "smoothly_curved",
        "smoothly_curved",
        "creased",
    ]
    for rec, cls in zip(records, expected):
        _assert_classifier_log_fields(rec)
        assert rec["deformation_class"] == cls, rec
        if cls in ("flat", "creased"):
            assert rec["surface_model"] is None
        else:
            # T6 selects the surface model (simple-to-complex) for curved pages.
            assert rec["surface_model"] in MODEL_NAMES, rec
        if cls == "creased":
            # T8: creased pages are split along the crease and stitched; each
            # block logs its own chosen surface model.
            assert isinstance(rec["crease_line"], dict), rec
            assert len(rec["crease_line"]["blocks"]) == 2
            for block in rec["crease_line"]["blocks"]:
                assert block["surface_model"] in (None,) + MODEL_NAMES, block
        # T3/T4/T5 log fields are preserved.
        for key in (
            "cues",
            "shape_cues_used",
            "cue_sufficiency",
            "text_line_residual_before",
            "text_line_residual_after",
            "vertical_stroke_straightness",
            "quality_score",
            "quality_score_before",
            "quality_score_after",
            "model_residuals",
            "isometric_deviation",
            "boundary_quad_residual",
            "boundary_rectangularity",
            "stages",
        ):
            assert key in rec, key
        assert "geometry" in rec["stages"]
        assert "cues_before" in rec["stages"]
        assert "cues_after" in rec["stages"]
        assert rec["quality_score_after"] > rec["quality_score_before"], rec


def test_quality_improves_for_each_rectifiable_family(tmp_path, run_cli):
    for family in ("similarity", "homography", "cylinder"):
        pdf, _ = _synth(run_cli, tmp_path, family, 3, 5, name=family)
        _, records = _rectify(
            run_cli,
            tmp_path,
            pdf,
            name=f"{family}_q",
            config=_no_photometric_config(tmp_path),
        )
        for rec in records:
            assert rec["quality_score_after"] > rec["quality_score_before"], rec
            assert rec["quality_score"] == rec["quality_score_after"]


def test_crease_pages_split_and_stitch_through_crease_branch(tmp_path, run_cli):
    pdf, _ = _synth(run_cli, tmp_path, "crease", 3, 0, name="crease")
    _, records = _rectify(
        run_cli, tmp_path, pdf, name="crease_out", config=_no_photometric_config(tmp_path)
    )
    assert len(records) == 3
    for rec in records:
        _assert_classifier_log_fields(rec)
        # T8: dual-evidence crease detection routes the page to the crease
        # split/per-block/stitch branch.
        assert rec["deformation_class"] == "creased", rec
        assert "crease_fallback" not in rec["flags"], rec
        # Surface models are logged per block for creased pages; the
        # top-level surface_model is only for smoothly curved pages.
        assert rec["surface_model"] is None, rec
        assert rec["stages"]["geometry"]["method"] == "crease_split_unroll"
        assert rec["stages"]["geometry"]["surface_model"] is None
        blocks = rec["crease_line"]["blocks"]
        assert len(blocks) == 2
        for block in blocks:
            assert block["deformation_class"] in ("flat", "smoothly_curved", "unclassified")
            if block["deformation_class"] == "smoothly_curved":
                assert block["surface_model"] in MODEL_NAMES, block


def test_classifier_rules_are_pure_and_handle_crease_evidence():
    from cassiopeia.classify import DeformationClassifier
    from cassiopeia.config import ConfigLoader

    cfg = ConfigLoader.load()
    base = {
        "boundary_quad_residual": 0.0008,
        "boundary_rectangularity": 0.99,
        "text_line_count": 8,
        "coverage": 0.1,
        "text_line_curvature_mean": 0.0,
        "text_line_curvature_abs_mean": 0.0,
        "text_line_curvature_sign_consistency": 1.0,
        "text_line_residual": 0.001,
        "horizontal_slope_mean_deg": 0.0,
        "vertical_stroke_straightness": 0.97,
        "vertical_stroke_count": 10,
        "ridge_present": False,
        "cue_sufficiency": True,
        "boundary_found": True,
        "boundary_height_sag": 0.0001,
        "boundary_kink_residual": 0.0,
    }
    flat = DeformationClassifier.classify(dict(base), cfg)
    assert flat.deformation_class == "flat"
    assert flat.confidence >= 0.5

    curved_feats = dict(base)
    curved_feats.update(
        {
            "text_line_curvature_mean": 0.07,
            "text_line_curvature_abs_mean": 0.07,
            "boundary_quad_residual": 0.012,
            "boundary_height_sag": 0.02,
        }
    )
    curved = DeformationClassifier.classify(curved_feats, cfg)
    assert curved.deformation_class == "smoothly_curved"
    assert curved.confidence >= 0.5

    # T8 dual evidence: curvature sign change alone is insufficient.
    sign_only = dict(curved_feats)
    sign_only.update(
        {
            "text_line_curvature_sign_consistency": 0.5,
            "curvature_sign_change": True,
            "ridge_present": False,
        }
    )
    sign_res = DeformationClassifier.classify(sign_only, cfg)
    assert sign_res.deformation_class != "creased"

    # Ridge evidence alone (e.g. shading band) is insufficient.
    ridge_feats = dict(curved_feats)
    ridge_feats["ridge_present"] = True
    ridge_feats["curvature_sign_change"] = False
    ridge = DeformationClassifier.classify(ridge_feats, cfg)
    assert ridge.deformation_class != "creased"

    # Both evidences together -> creased.
    creased_feats = dict(curved_feats)
    creased_feats.update(
        {
            "ridge_present": True,
            "curvature_sign_change": True,
            "curvature_left": -0.03,
            "curvature_right": 0.03,
            "sign_left": -1,
            "sign_right": 1,
        }
    )
    creased = DeformationClassifier.classify(creased_feats, cfg)
    assert creased.deformation_class == "creased"
    assert creased.crease_candidate is True

    # Boundary-curve kink is a diagnostic feature only, not crease evidence.
    kink_feats = dict(curved_feats)
    kink_feats.update(
        {
            "text_line_curvature_abs_mean": 0.06,
            "text_line_curvature_mean": 0.06,
            "boundary_kink_residual": 0.08,
            "boundary_height_sag": 0.02,
        }
    )
    kink = DeformationClassifier.classify(kink_feats, cfg)
    assert kink.deformation_class != "creased"
    assert kink.features["ridge_present"] is False

    unclassified_feats = dict(base)
    unclassified_feats.update({"cue_sufficiency": False, "text_line_count": 0, "coverage": 0.0})
    unclassified = DeformationClassifier.classify(unclassified_feats, cfg)
    assert unclassified.deformation_class == "unclassified"
    assert unclassified.confidence <= 0.49


def test_classifier_thresholds_are_configurable(tmp_path, run_cli):
    pdf, _ = _synth(run_cli, tmp_path, "cylinder", 2, 0, name="cfg_cyl")
    config = _no_photometric_config(
        tmp_path,
        "\n[classifier]\ncurvature_zero_tol = 0.2\nboundary_sag_zero_tol = 0.1\n"
        "boundary_residual_flat_max = 0.1\nvertical_stroke_straight_min = 0.5\n"
        "boundary_rectangularity_flat_min = 0.5\n",
    )
    _, records = _rectify(run_cli, tmp_path, pdf, name="cfg_cyl_out", config=config)
    assert len(records) == 2
    for rec in records:
        assert rec["deformation_class"] == "flat", rec
        assert rec["stages"]["geometry"]["method"] == "homography"


def test_default_toml_contains_classifier_defaults():
    from cassiopeia.config import DEFAULT_CONFIG, ConfigLoader

    loaded = ConfigLoader.load(REPO_ROOT / "config" / "default.toml")
    assert loaded == DEFAULT_CONFIG
    assert "classifier" in loaded
    for key in (
        "curvature_zero_tol",
        "boundary_sag_zero_tol",
        "boundary_residual_flat_max",
        "vertical_stroke_straight_min",
        "boundary_rectangularity_flat_min",
        "unclassified_confidence_max",
    ):
        assert key in loaded["classifier"], key
