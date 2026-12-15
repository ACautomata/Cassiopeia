"""Behaviour tests for T5 cylindrical isometric unrolling (issue #8)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from pdf_helpers import read_log, render_at_image_resolution

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

SEEDS = (0, 1, 2, 3)
PAGES_PER_SEED = 3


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
    """Isolate T5 geometry from the T9 photometric stage (pixel comparisons)."""
    path = tmp_path / "t5_no_photometric.toml"
    path.write_text("[photometric]\nenabled = false\n", encoding="utf-8")
    return path


def _rectify(
    run_cli, tmp_path, in_pdf, truth=None, name="rectified", isolate_photometric=False
):
    out_pdf = tmp_path / f"{name}.pdf"
    log = tmp_path / f"{name}.jsonl"
    args = ["rectify", in_pdf, "-o", out_pdf, "--log", log]
    if truth is not None:
        args += ["--truth", truth]
    if isolate_photometric:
        args += ["--config", _no_photometric_config(tmp_path)]
    result = run_cli(*args)
    assert result.returncode == 0, result.stderr
    return out_pdf, read_log(log)


def _decode_source_png(truth_page):
    import base64
    import io
    from PIL import Image

    data = base64.b64decode(truth_page["source_png_base64"])
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def _isometric_tolerance():
    from cassiopeia.config import load_config

    return float(load_config()["geometry"]["isometric_tolerance"])


def test_cylinder_pages_unrolled_isometrically_within_tolerance(tmp_path, run_cli):
    """Synthetic cylinder pages: curved pages unroll, log fields + deviation + quality."""
    import pymupdf

    tol = _isometric_tolerance()
    records = []
    for seed in SEEDS:
        pdf, truth_path = _synth(
            run_cli, tmp_path, "cylinder", PAGES_PER_SEED, seed, name="cyl"
        )
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        out_pdf, recs = _rectify(
            run_cli,
            tmp_path,
            pdf,
            truth=truth_path,
            name=f"cyl_out_s{seed}",
            isolate_photometric=True,
        )
        assert len(recs) == PAGES_PER_SEED
        out_doc = pymupdf.open(str(out_pdf))
        assert len(out_doc) == PAGES_PER_SEED
        for rec, truth_page in zip(recs, truth["pages"]):
            assert rec["deformation_class"] == "smoothly_curved", rec
            assert rec["surface_model"] == "cylinder", rec
            assert "unfold_skipped" not in rec["flags"]
            dev = rec["isometric_deviation"]
            assert isinstance(dev, (int, float)) and not isinstance(dev, bool)
            assert math.isfinite(dev) and dev >= 0.0
            assert dev <= tol, f"page {rec['page_index']}: dev {dev} > tol {tol}"
            assert rec["text_line_residual_after"] < rec["text_line_residual_before"], rec
            assert rec["quality_score_after"] > rec["quality_score_before"], rec
            assert rec["quality_score"] == rec["quality_score_after"]

            # Diagnostics exposed for T6 / debugging.
            geom = rec["stages"]["geometry"]
            assert geom["method"] == "cylinder_unroll"
            assert isinstance(geom["depth_parameter"], (int, float))
            assert geom["depth_parameter"] > 0.0
            assert isinstance(geom["fit_residual_px"], (int, float))
            assert isinstance(geom["boundary"], dict)
            assert isinstance(rec["model_residuals"], dict)
            assert math.isfinite(rec["model_residuals"]["cylinder"])

            # The rectified raster must actually look like the truth flat source
            # (not just a log claim).
            rendered = render_at_image_resolution(
                out_doc, rec["page_index"], np.zeros((truth_page["height_px"], truth_page["width_px"], 3), dtype=np.uint8)
            )
            src = _decode_source_png(truth_page)
            assert rendered.shape == src.shape
            mean_abs = float(np.abs(rendered.astype(np.int16) - src.astype(np.int16)).mean())
            assert mean_abs < 8.0, f"page {rec['page_index']}: mean abs diff {mean_abs}"
            records.append(rec)
        out_doc.close()

    within = sum(1 for rec in records if rec["isometric_deviation"] <= tol)
    assert len(records) == len(SEEDS) * PAGES_PER_SEED
    assert within / len(records) >= 0.95


def test_blank_cylinder_page_skips_unfold_and_passes_through(tmp_path, run_cli):
    pdf, truth_path = _synth(
        run_cli, tmp_path, "cylinder", 3, seed=4, content="blank", name="blank"
    )
    out_pdf, records = _rectify(
        run_cli,
        tmp_path,
        pdf,
        truth=truth_path,
        name="blank_out",
        isolate_photometric=True,
    )
    assert len(records) == 3
    import pymupdf

    in_doc = pymupdf.open(str(pdf))
    out_doc = pymupdf.open(str(out_pdf))
    for i, rec in enumerate(records):
        assert rec["cue_sufficiency"] is False
        assert "unfold_skipped" in rec["flags"], rec
        dummy = np.zeros((in_doc[i].get_pixmap().height, in_doc[i].get_pixmap().width, 3), dtype=np.uint8)
        # Render both PDFs at the embedded image resolution and require exact equality.
        in_rect = in_doc[i].rect
        out_rect = out_doc[i].rect
        assert abs(in_rect.width - out_rect.width) < 1e-6
        assert abs(in_rect.height - out_rect.height) < 1e-6
        pix_in = in_doc[i].get_pixmap(matrix=pymupdf.Matrix(480 / in_rect.width, 640 / in_rect.height), alpha=False)
        pix_out = out_doc[i].get_pixmap(matrix=pymupdf.Matrix(480 / out_rect.width, 640 / out_rect.height), alpha=False)
        in_arr = np.frombuffer(pix_in.samples, dtype=np.uint8).reshape(pix_in.height, pix_in.width, pix_in.n)[:, :, :3]
        out_arr = np.frombuffer(pix_out.samples, dtype=np.uint8).reshape(pix_out.height, pix_out.width, pix_out.n)[:, :, :3]
        assert np.array_equal(in_arr, out_arr), "skipped page output pixels must equal input"


def test_flat_similarity_page_is_not_unrolled(tmp_path, run_cli):
    pdf, _ = _synth(run_cli, tmp_path, "similarity", 2, seed=3, name="sim")
    out_pdf, records = _rectify(run_cli, tmp_path, pdf, name="sim_out")
    for rec in records:
        assert rec["surface_model"] != "cylinder", rec
        assert rec["deformation_class"] != "smoothly_curved", rec
        assert "unfold_skipped" not in rec["flags"], rec
        if rec["deformation_class"] is None:
            # T5 alone leaves flat pages untouched; after T3 merges they are
            # rectified as "flat".
            pass


def test_ruling_arc_length_is_preserved_measured_from_truth_field(tmp_path, run_cli):
    """Isometricity along rulings: source vertical grid steps map to equal arc length."""
    import pymupdf

    from cassiopeia.config import load_config
    from cassiopeia.geom.unroll import unroll_cylinder
    from cassiopeia.pdf_io import extract_page_raster

    config = load_config()
    tol = _isometric_tolerance()
    pdf, truth_path = _synth(run_cli, tmp_path, "cylinder", 3, seed=5, name="arc")
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    doc = pymupdf.open(str(pdf))
    try:
        for page_index, truth_page in enumerate(truth["pages"]):
            page = doc[page_index]
            raster = extract_page_raster(doc, page, config["pdf"])
            result = unroll_cylinder(raster.rgb, config)
            assert result is not None
            field = truth_page["deformation_field"]
            gu = np.asarray(field["grid_u"], dtype=float)
            gv = np.asarray(field["grid_v"], dtype=float)
            gx = np.asarray(field["grid_x"], dtype=float)
            gy = np.asarray(field["grid_y"], dtype=float)
            height_out = result.mapping.height_out
            width_out = result.mapping.width_out
            truth_w = float(truth_page["width_px"])
            truth_h = float(truth_page["height_px"])
            found_u, found_v = result.image_to_flat(gx, gy)

            # Rulings are vertical in the flat output: u is constant along v.
            column_u_spread = float(
                np.max(np.ptp(found_u, axis=0)) * (width_out / truth_w)
            )
            assert column_u_spread < 2.0, column_u_spread

            # Arc length along each ruling matches the true vertical grid step.
            dv = np.diff(gv) * (height_out / truth_h)
            rel_errors = []
            for col in range(len(gu)):
                seg = np.hypot(
                    np.diff(found_u[:, col]), np.diff(found_v[:, col])
                )
                rel_errors.extend((np.abs(seg - dv) / dv).tolist())
            max_rel = float(max(rel_errors))
            assert max_rel <= max(tol, 0.005), f"page {page_index}: {max_rel}"
    finally:
        doc.close()


def test_unroll_performs_exactly_one_remap(tmp_path, run_cli):
    """The unroller resamples the source raster exactly once (single interpolation)."""
    import pymupdf

    from cassiopeia.config import load_config
    from cassiopeia.geom import unroll as unroll_mod
    from cassiopeia.pdf_io import extract_page_raster

    config = load_config()
    pdf, _ = _synth(run_cli, tmp_path, "cylinder", 2, seed=6, name="one_remap")
    doc = pymupdf.open(str(pdf))
    try:
        raster = extract_page_raster(doc, doc[0], config["pdf"])
        calls = {"n": 0}
        real_remap = unroll_mod.cv2.remap

        def counted_remap(*args, **kwargs):
            calls["n"] += 1
            return real_remap(*args, **kwargs)

        unroll_mod.cv2.remap = counted_remap
        try:
            result = unroll_mod.unroll_cylinder(raster.rgb, config)
        finally:
            unroll_mod.cv2.remap = real_remap
        assert result is not None
        assert calls["n"] == 1
        assert result.remap_calls == 1
        assert result.image.shape == raster.rgb.shape
    finally:
        doc.close()


def test_cylinder_isometric_deviation_without_truth_uses_internal_residual(
    tmp_path, run_cli
):
    pdf, _ = _synth(run_cli, tmp_path, "cylinder", 2, seed=7, name="no_truth")
    _, records = _rectify(run_cli, tmp_path, pdf, name="no_truth_out")
    for rec in records:
        assert rec["surface_model"] == "cylinder"
        assert rec["deformation_class"] == "smoothly_curved"
        dev = rec["isometric_deviation"]
        assert isinstance(dev, (int, float)) and not isinstance(dev, bool)
        assert math.isfinite(dev) and dev >= 0.0
        assert math.isfinite(rec["model_residuals"]["cylinder"])
