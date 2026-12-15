"""Behaviour tests for T8 crease pages: dual-evidence detection, splitting,
per-block classification/rectification and stitching (issue #11)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from pdf_helpers import add_raster_page, read_log, save_pdf

REPO_ROOT = Path(__file__).resolve().parents[1]

SEEDS = (0, 1, 2, 3)
PAGES_PER_SEED = 5
BLOCK_KEYS = ("bbox", "deformation_class", "surface_model", "confidence")


def _no_photometric_config(tmp_path):
    path = tmp_path / "t8_no_photometric.toml"
    path.write_text("[photometric]\nenabled = false\n", encoding="utf-8")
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


def _rectify(run_cli, tmp_path, in_pdf, truth=None, name="rectified", config=None):
    out_pdf = tmp_path / f"{name}.pdf"
    log = tmp_path / f"{name}.jsonl"
    args = ["rectify", in_pdf, "-o", out_pdf, "--log", log]
    if truth is not None:
        args += ["--truth", truth]
    if config is not None:
        args += ["--config", config]
    result = run_cli(*args)
    assert result.returncode == 0, result.stderr
    return out_pdf, read_log(log)


def _truth_crease_x(truth_page):
    """Truth crease column in input image coordinates.

    The crease sits at source ``u_c = crease_u_ratio * width_px`` at page
    mid-height; map it through the truth deformation field (bilinear
    interpolation on the field grid).  For the crease family the cross-section
    is centred at the crease so the image crease line is the vertical line
    ``x = tx``; mapping through the field recovers it independently of the
    synth parameters.
    """
    field = truth_page["deformation_field"]
    gu = np.asarray(field["grid_u"], dtype=float)
    gv = np.asarray(field["grid_v"], dtype=float)
    gx = np.asarray(field["grid_x"], dtype=float)
    width = float(truth_page["width_px"])
    height = float(truth_page["height_px"])
    params = truth_page["params"]
    uc = float(params["crease_u_ratio"]) * width
    vc = height / 2.0
    iv = int(np.clip(np.searchsorted(gv, vc) - 1, 0, len(gv) - 2))
    tv = (vc - gv[iv]) / max(gv[iv + 1] - gv[iv], 1e-9)
    row = (1.0 - tv) * gx[iv] + tv * gx[iv + 1]
    iu = int(np.clip(np.searchsorted(gu, uc) - 1, 0, len(gu) - 2))
    tu = (uc - gu[iu]) / max(gu[iu + 1] - gu[iu], 1e-9)
    return float((1.0 - tu) * row[iu] + tu * row[iu + 1])


def test_crease_pages_split_recurse_rectify_and_stitch(tmp_path, run_cli):
    """4 seeds x 5 pages: dual evidence, split blocks, rectification, location."""
    from cassiopeia.config import load_config

    config = load_config()
    crease_cfg = config["crease"]
    line_tol = float(crease_cfg["crease_line_tolerance_px"])
    dev_tol = float(crease_cfg["truth_deviation_tolerance"])
    import pymupdf

    classes = []
    line_errors = []
    deviations = []
    quality_improved = []
    block_classes = []
    total_pages = 0
    total_out_pages = 0
    for seed in SEEDS:
        pdf, truth_path = _synth(
            run_cli, tmp_path, "crease", PAGES_PER_SEED, seed, name="crease"
        )
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        out_pdf, records = _rectify(
            run_cli,
            tmp_path,
            pdf,
            truth=truth_path,
            name=f"crease_out_s{seed}",
            config=_no_photometric_config(tmp_path),
        )
        out_doc = pymupdf.open(str(out_pdf))
        out_pages = len(out_doc)
        out_doc.close()
        assert out_pages == len(records) == PAGES_PER_SEED
        total_pages += len(records)
        total_out_pages += out_pages
        for rec, truth_page in zip(records, truth["pages"]):
            assert rec["deformation_class"] == "creased", rec
            classes.append(rec["deformation_class"])

            # Dual evidence logged in features and stages.
            feats = rec["features"]
            assert feats["ridge_present"] is True
            assert feats["ridge_strength"] >= float(crease_cfg["ridge_min_strength"])
            assert feats["curvature_sign_change"] is True
            assert feats["sign_left"] * feats["sign_right"] < 0
            assert abs(feats["curvature_left"]) >= float(
                crease_cfg["curvature_sign_change_min_magnitude"]
            )
            assert abs(feats["curvature_right"]) >= float(
                crease_cfg["curvature_sign_change_min_magnitude"]
            )
            ev = rec["stages"]["crease_detection"]
            assert ev["evidence"]["ridge"] is True
            assert ev["evidence"]["curvature_sign_change"] is True
            assert ev["crease_detected"] is True
            assert math.isfinite(ev["ridge_strength"])
            assert ev["curvature"]["sign_left"] * ev["curvature"]["sign_right"] < 0

            # Crease line in input image coordinates + per-block classification.
            cl = rec["crease_line"]
            assert isinstance(cl, dict), rec
            for key in (
                "point",
                "direction",
                "x_at_mid",
                "x_top",
                "x_bottom",
                "coordinate_frame",
                "blocks",
            ):
                assert key in cl, key
            x_mid = float(cl["x_at_mid"])
            assert 0.0 < x_mid < float(truth_page["width_px"])
            assert len(cl["blocks"]) == 2
            left, right = cl["blocks"]
            assert left["bbox"][2] == pytest.approx(x_mid, abs=1e-6)
            assert right["bbox"][0] == pytest.approx(x_mid, abs=1e-6)
            assert left["bbox"][0] < left["bbox"][2] < right["bbox"][2]
            for block in cl["blocks"]:
                for key in BLOCK_KEYS:
                    assert key in block, key
                x0, y0, x1, y1 = block["bbox"]
                assert 0.0 <= x0 < x1 <= float(truth_page["width_px"])
                assert 0.0 <= y0 < y1 <= float(truth_page["height_px"])
                assert block["deformation_class"] in (
                    "flat",
                    "smoothly_curved",
                    "unclassified",
                ), block
                assert 0.0 <= block["confidence"] <= 1.0
                block_classes.append(block["deformation_class"])
            assert rec["stages"]["geometry"]["method"] == "crease_split_unroll"
            assert len(rec["stages"]["geometry"]["blocks"]) == 2

            # Crease location error against truth.
            x_truth = _truth_crease_x(truth_page)
            err = abs(x_mid - x_truth)
            line_errors.append(err)

            # Rectified geometry deviation against truth.
            dev = float(rec["isometric_deviation"])
            deviations.append(dev)
            truth_dev = rec["stages"]["geometry"].get("truth_deviation")
            assert truth_dev is not None
            assert float(truth_dev["normalized"]) == pytest.approx(dev, rel=1e-6)

            quality_improved.append(
                rec["quality_score_after"] > rec["quality_score_before"]
            )
            assert rec["quality_score"] == rec["quality_score_after"]

    n = len(classes)
    assert total_pages == total_out_pages == len(SEEDS) * PAGES_PER_SEED
    # Output pages are 1:1 with input pages (verified per seed above).
    assert n == 20
    assert classes.count("creased") / n >= 0.95, classes
    within = sum(1 for e in line_errors if e <= line_tol)
    assert within / n >= 0.95, (within, line_errors)
    assert max(line_errors) <= line_tol + 1e-6, line_errors
    assert max(deviations) <= dev_tol + 1e-6, deviations
    assert sum(quality_improved) / n >= 0.95, quality_improved
    assert block_classes.count("smoothly_curved") / len(block_classes) >= 0.95


def test_shading_only_dark_band_is_not_creased(tmp_path, run_cli):
    """A cylinder page with an added dark Gaussian band has a ridge but no
    curvature sign change: it must not be classified creased."""
    from cassiopeia.synth.generator import generate_pages

    spec = generate_pages("cylinder", 1, seed=0, content="text")[0]
    rgb = spec.image_rgb.copy()
    height, width = rgb.shape[:2]
    xs = np.arange(width, dtype=float) + 0.5
    xc = 0.5 * width
    factor = 1.0 - 0.35 * np.exp(-((xs - xc) ** 2) / (2.0 * 3.0 ** 2))
    shaded = np.clip(
        rgb.astype(np.float32) * factor[None, :, None], 0, 255
    ).astype(np.uint8)
    in_pdf = tmp_path / "shading_only.pdf"
    save_pdf(in_pdf, lambda doc: add_raster_page(doc, shaded))
    out_pdf, records = _rectify(
        run_cli,
        tmp_path,
        in_pdf,
        name="shading_only_out",
        config=_no_photometric_config(tmp_path),
    )
    import pymupdf

    out_doc = pymupdf.open(str(out_pdf))
    assert len(out_doc) == 1
    out_doc.close()
    assert len(records) == 1
    rec = records[0]
    assert rec["deformation_class"] != "creased", rec
    # The dark band fires the ridge evidence, but only one evidence is present.
    ev = rec["stages"]["crease_detection"]
    assert ev["ridge_present"] is True, ev
    assert ev["curvature_sign_change"] is False, ev
    assert ev["crease_detected"] is False, ev
    assert rec["crease_line"] is None
    # Ideally the page remains on the smoothly-curved branch.
    assert rec["deformation_class"] == "smoothly_curved", rec
    assert rec["quality_score_after"] > rec["quality_score_before"], rec


def test_single_crease_evidence_is_insufficient():
    """Classifier dual-evidence rule: ridge-only and sign-change-only reject."""
    from cassiopeia.classify import classify
    from cassiopeia.config import load_config

    cfg = load_config()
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
        "curvature_sign_change": False,
        "cue_sufficiency": True,
        "boundary_found": True,
        "boundary_height_sag": 0.0001,
        "boundary_kink_residual": 0.0,
    }
    curved = dict(base)
    curved.update(
        {
            "text_line_curvature_mean": 0.07,
            "text_line_curvature_abs_mean": 0.07,
            "boundary_quad_residual": 0.012,
            "boundary_height_sag": 0.02,
        }
    )
    ridge_only = dict(curved)
    ridge_only["ridge_present"] = True
    assert classify(ridge_only, cfg).deformation_class != "creased"

    sign_only = dict(curved)
    sign_only["curvature_sign_change"] = True
    assert classify(sign_only, cfg).deformation_class != "creased"

    kink_only = dict(curved)
    kink_only["boundary_kink_residual"] = 0.08
    assert classify(kink_only, cfg).deformation_class != "creased"

    both = dict(curved)
    both["ridge_present"] = True
    both["curvature_sign_change"] = True
    creased = classify(both, cfg)
    assert creased.deformation_class == "creased"
    assert creased.crease_candidate is True


def test_mixed_pdf_one_to_one_with_crease_handled(tmp_path, run_cli):
    """Mixed-family PDF: 1:1 output pages, creased pages split and stitched."""
    from cassiopeia.config import load_config
    import pymupdf

    tol = float(load_config()["crease"]["truth_deviation_tolerance"])
    pdf, truth_path = _synth(
        run_cli, tmp_path, "all", 6, 3, name="mixed_t8"
    )
    out_pdf, records = _rectify(
        run_cli,
        tmp_path,
        pdf,
        truth=truth_path,
        name="mixed_t8_out",
        config=_no_photometric_config(tmp_path),
    )
    out_doc = pymupdf.open(str(out_pdf))
    assert len(out_doc) == len(records) == 6
    out_doc.close()
    creased = []
    for rec in records:
        if rec["deformation_class"] == "creased":
            creased.append(rec)
            cl = rec["crease_line"]
            assert isinstance(cl, dict)
            assert len(cl["blocks"]) == 2
            assert rec["stages"]["geometry"]["method"] == "crease_split_unroll"
            assert float(rec["isometric_deviation"]) <= tol
    assert creased, [r["deformation_class"] for r in records]


def test_crease_config_defaults_and_parity():
    from cassiopeia.config import DEFAULT_CONFIG, load_config

    assert "crease" in DEFAULT_CONFIG
    for key in (
        "ridge_smooth_sigma",
        "ridge_profile_half_width_px",
        "ridge_min_strength",
        "ridge_min_contrast",
        "curvature_sign_change_min_magnitude",
        "block_curvature_min",
        "crease_line_tolerance_px",
        "truth_deviation_tolerance",
    ):
        assert key in DEFAULT_CONFIG["crease"], key
    assert load_config(str(REPO_ROOT / "config" / "default.toml")) == DEFAULT_CONFIG
