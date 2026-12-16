"""Behaviour tests for T6 cone / general-developable models and model selection.

Surface-model selection is simple-to-complex (ADR 0001): cylinder -> cone ->
general_developable.  The first candidate whose normalized residual falls
within its tolerance wins.  Every curved page logs all three candidate
residuals in ``model_residuals``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from pdf_helpers import read_log, render_at_image_resolution

REPO_ROOT = Path(__file__).resolve().parents[1]

SEEDS = (0, 1, 2)
PAGES_PER_SEED = 5
MODEL_NAMES = ("cylinder", "cone", "general_developable")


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


def _no_photometric_config(tmp_path):
    """Isolate geometry from the T9 photometric stage (pixel comparisons)."""
    path = tmp_path / "t6_no_photometric.toml"
    path.write_text("[photometric]\nenabled = false\n", encoding="utf-8")
    return path


def _rectify(run_cli, tmp_path, in_pdf, truth=None, name="rectified", extra=()):
    out_pdf = tmp_path / f"{name}.pdf"
    log = tmp_path / f"{name}.jsonl"
    args = ["rectify", in_pdf, "-o", out_pdf, "--log", log]
    if truth is not None:
        args += ["--truth", truth]
    args += ["--config", _no_photometric_config(tmp_path)]
    args += list(extra)
    result = run_cli(*args)
    assert result.returncode == 0, result.stderr
    return out_pdf, read_log(log)


def _decode_source_png(truth_page):
    import base64
    import io
    from PIL import Image

    data = base64.b64decode(truth_page["source_png_base64"])
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def _geometry_cfg():
    from cassiopeia.config import ConfigLoader

    return ConfigLoader.load()["geometry"]


def _assert_three_residuals(rec):
    residuals = rec["model_residuals"]
    assert isinstance(residuals, dict), rec
    assert set(MODEL_NAMES) <= set(residuals), residuals
    for name in MODEL_NAMES:
        value = residuals[name]
        assert isinstance(value, (int, float)) and not isinstance(value, bool), (
            name,
            value,
        )
        assert math.isfinite(float(value)) and float(value) >= 0.0, (name, value)


def _run_family(run_cli, tmp_path, family, name):
    """Generate and rectify 3 seeds x 5 pages of one synth family."""
    from cassiopeia.config import ConfigLoader

    tol_iso = float(ConfigLoader.load()["geometry"]["isometric_tolerance"])
    records = []
    pixel_checks = []
    for seed in SEEDS:
        pdf, truth_path = _synth(
            run_cli, tmp_path, family, PAGES_PER_SEED, seed, name=name
        )
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        out_pdf, recs = _rectify(
            run_cli,
            tmp_path,
            pdf,
            truth=truth_path,
            name=f"{name}_out_s{seed}",
        )
        assert len(recs) == PAGES_PER_SEED
        import pymupdf

        out_doc = pymupdf.open(str(out_pdf))
        try:
            for rec, truth_page in zip(recs, truth["pages"]):
                assert rec["deformation_class"] == "smoothly_curved", rec
                assert rec["surface_model"] in MODEL_NAMES, rec
                _assert_three_residuals(rec)
                dev = rec["isometric_deviation"]
                assert isinstance(dev, (int, float)) and not isinstance(dev, bool)
                assert math.isfinite(float(dev)) and float(dev) >= 0.0
                records.append((rec, float(dev), tol_iso))
                if rec["page_index"] == 0:
                    rendered = render_at_image_resolution(
                        out_doc,
                        rec["page_index"],
                        np.zeros(
                            (
                                truth_page["height_px"],
                                truth_page["width_px"],
                                3,
                            ),
                            dtype=np.uint8,
                        ),
                    )
                    src = _decode_source_png(truth_page)
                    mean_abs = float(
                        np.abs(
                            rendered.astype(np.int16) - src.astype(np.int16)
                        ).mean()
                    )
                    pixel_checks.append(mean_abs)
        finally:
            out_doc.close()
    return records, pixel_checks


def test_cone_pages_select_cone_and_unroll_within_tolerance(tmp_path, run_cli):
    geom = _geometry_cfg()
    tol_cone = float(geom["model_tolerance_cone"])
    tol_cyl = float(geom["model_tolerance_cylinder"])
    records, pixel_checks = _run_family(run_cli, tmp_path, "cone", "cone")
    total = len(records)
    selected = sum(1 for rec, _, _ in records if rec["surface_model"] == "cone")
    assert selected / total >= 0.8, f"{selected}/{total} selected cone"
    for rec, dev, tol_iso in records:
        assert rec["surface_model"] == "cone", rec["surface_model"]
        assert dev <= tol_iso, f"page {rec['page_index']}: dev {dev} > {tol_iso}"
        residuals = rec["model_residuals"]
        assert residuals["cone"] <= tol_cone, residuals
        # Cone must not have been selected on a cylinder fit that passed.
        assert residuals["cylinder"] > tol_cyl, residuals
    assert max(pixel_checks) < 8.0, pixel_checks


def test_general_developable_pages_select_general_and_unroll_within_tolerance(
    tmp_path, run_cli
):
    geom = _geometry_cfg()
    tol_gen = float(geom["model_tolerance_general_developable"])
    tol_cyl = float(geom["model_tolerance_cylinder"])
    tol_cone = float(geom["model_tolerance_cone"])
    records, pixel_checks = _run_family(
        run_cli, tmp_path, "general_developable", "general"
    )
    total = len(records)
    selected = sum(
        1 for rec, _, _ in records if rec["surface_model"] == "general_developable"
    )
    assert selected / total >= 0.8, f"{selected}/{total} selected general_developable"
    for rec, dev, tol_iso in records:
        assert rec["surface_model"] == "general_developable", rec["surface_model"]
        assert dev <= tol_iso, f"page {rec['page_index']}: dev {dev} > {tol_iso}"
        residuals = rec["model_residuals"]
        assert residuals["general_developable"] <= tol_gen, residuals
        # Simpler models were tried first and did not pass their tolerances.
        assert residuals["cylinder"] > tol_cyl, residuals
        assert residuals["cone"] > tol_cone, residuals
    assert max(pixel_checks) < 8.0, pixel_checks


def test_cylinder_pages_still_select_cylinder_not_overfit(tmp_path, run_cli):
    geom = _geometry_cfg()
    tol_cyl = float(geom["model_tolerance_cylinder"])
    records, pixel_checks = _run_family(run_cli, tmp_path, "cylinder", "cylinder")
    total = len(records)
    selected = sum(1 for rec, _, _ in records if rec["surface_model"] == "cylinder")
    assert selected / total >= 0.9, f"{selected}/{total} selected cylinder"
    for rec, dev, tol_iso in records:
        assert rec["surface_model"] == "cylinder", rec["surface_model"]
        assert dev <= tol_iso, f"page {rec['page_index']}: dev {dev} > {tol_iso}"
        assert rec["model_residuals"]["cylinder"] <= tol_cyl, rec["model_residuals"]
    assert max(pixel_checks) < 8.0, pixel_checks


def test_model_residuals_logged_for_every_curved_page_without_truth(tmp_path, run_cli):
    """All three candidate residuals are logged numerically even without truth."""
    for family in ("cylinder", "cone", "general_developable"):
        pdf, _ = _synth(run_cli, tmp_path, family, 2, seed=7, name=f"nolog_{family}")
        _, recs = _rectify(run_cli, tmp_path, pdf, name=f"nolog_{family}_out")
        for rec in recs:
            assert rec["deformation_class"] == "smoothly_curved"
            assert rec["surface_model"] in MODEL_NAMES
            _assert_three_residuals(rec)
            assert rec["isometric_deviation"] is not None
            assert rec["stages"]["geometry"]["model_residuals"] == rec["model_residuals"]


def test_force_model_each_surface_model(tmp_path, run_cli):
    from cassiopeia.config import ConfigLoader

    tol_iso = float(ConfigLoader.load()["geometry"]["isometric_tolerance"])
    cases = (
        ("cylinder", "cylinder"),
        ("cone", "cone"),
        ("general_developable", "general_developable"),
    )
    for family, forced in cases:
        pdf, truth = _synth(run_cli, tmp_path, family, 2, seed=3, name=f"force_{family}")
        out_pdf, recs = _rectify(
            run_cli,
            tmp_path,
            pdf,
            truth=truth,
            name=f"force_{family}_out",
            extra=("--force-model", forced),
        )
        for rec in recs:
            assert rec["surface_model"] == forced, rec
            assert rec["deformation_class"] == "smoothly_curved"
            _assert_three_residuals(rec)
            dev = rec["isometric_deviation"]
            assert isinstance(dev, (int, float)) and dev <= tol_iso, dev
            assert rec["stages"]["geometry"].get("forced_model") is True
        if forced == "cone":
            # Forced cone unroll must beat just fitting/choosing the wrong simpler model.
            assert all(r["surface_model"] == "cone" for r in recs)


def test_force_model_bypasses_tolerance_selection(tmp_path, run_cli):
    """Forcing cylinder on a general-developable page bypasses tolerance rejection."""
    geom = _geometry_cfg()
    tol_cyl = float(geom["model_tolerance_cylinder"])
    pdf, truth = _synth(
        run_cli, tmp_path, "general_developable", 1, seed=0, name="force_bypass"
    )
    _, recs = _rectify(
        run_cli,
        tmp_path,
        pdf,
        truth=truth,
        name="force_bypass_out",
        extra=("--force-model", "cylinder"),
    )
    rec = recs[0]
    assert rec["surface_model"] == "cylinder", rec
    assert rec["deformation_class"] == "smoothly_curved"
    _assert_three_residuals(rec)
    assert rec["model_residuals"]["cylinder"] > tol_cyl
    assert rec["stages"]["geometry"].get("forced_model") is True


def test_invalid_force_model_is_rejected(tmp_path, run_cli):
    pdf, truth = _synth(run_cli, tmp_path, "cone", 1, seed=0, name="force_bad")
    out_pdf = tmp_path / "force_bad_out.pdf"
    log = tmp_path / "force_bad.jsonl"
    result = run_cli(
        "rectify",
        pdf,
        "-o",
        out_pdf,
        "--log",
        log,
        "--force-model",
        "sphere",
    )
    assert result.returncode == 2, (result.returncode, result.stderr)
    assert "sphere" in result.stderr or "invalid choice" in result.stderr


def test_curved_pages_with_low_cues_still_skip_unfold(tmp_path, run_cli):
    """Cue insufficiency keeps the T5 unfold_skipped pass-through behaviour."""
    pdf, truth = _synth(
        run_cli, tmp_path, "cone", 2, seed=4, content="blank", name="cone_blank"
    )
    out_pdf, recs = _rectify(
        run_cli, tmp_path, pdf, truth=truth, name="cone_blank_out"
    )
    for rec in recs:
        assert rec["cue_sufficiency"] is False
        assert "unfold_skipped" in rec["flags"], rec
        assert rec["color_type"] is None
        assert "photometric_skipped" in rec["photometric_flags"]
        assert rec["stages"]["photometric"].get("skipped") is True
