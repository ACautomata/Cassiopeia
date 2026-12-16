"""Behavior tests for T9 photometric processing (CLI `cassiopeia rectify`)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from cassiopeia.config import DEFAULT_CONFIG, load_config
from cassiopeia.synth.page import render_flat_page
from pdf_helpers import (
    add_raster_page,
    add_vector_page,
    assert_rect_approx,
    pattern_image,
    read_log,
    render_at_image_resolution,
    render_page,
    save_pdf,
)

W, H = 480, 640
DPI = 300.0


def _synth_page(tmp_path, run_cli, content, seed=3, family="similarity", name=None):
    name = name or f"synth_{content}"
    in_pdf = tmp_path / f"{name}.pdf"
    truth_path = tmp_path / f"{name}.truth.json"
    result = run_cli(
        "synth",
        "--family",
        family,
        "--pages",
        "1",
        "--seed",
        str(seed),
        "-o",
        in_pdf,
        "--truth",
        truth_path,
        "--content",
        content,
        "--width",
        str(W),
        "--height",
        str(H),
    )
    assert result.returncode == 0, result.stderr
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    return in_pdf, truth["pages"][0]


def _rectify(run_cli, in_pdf, out_pdf, log, *extra):
    result = run_cli("rectify", in_pdf, "-o", out_pdf, "--log", log, *extra)
    assert result.returncode == 0, result.stderr
    return read_log(log)


def _input_raster(in_pdf):
    """Decode the single Flate RGB image embedded by the synth generator."""
    doc = pymupdf.open(str(in_pdf))
    try:
        page = doc[0]
        imgs = page.get_images(full=True)
        assert len(imgs) == 1
        xref, width, height = imgs[0][0], imgs[0][2], imgs[0][3]
        raw = np.frombuffer(doc.xref_stream(xref), dtype=np.uint8)
        return raw.reshape(height, width, 3).copy()
    finally:
        doc.close()


def _render_output(out_pdf, index, width=W, height=H):
    doc = pymupdf.open(str(out_pdf))
    try:
        rect = doc[index].rect
        return render_page(doc, index, width / rect.width, height / rect.height)
    finally:
        doc.close()


def _render_geometry_only(tmp_path, run_cli, in_pdf):
    """Render a page with the T9 photometric stage disabled (geometry output)."""
    cfg = tmp_path / "no_photometric.toml"
    cfg.write_text("[photometric]\nenabled = false\n", encoding="utf-8")
    out_pdf = tmp_path / "no_photo.pdf"
    log = tmp_path / "no_photo.jsonl"
    rec = _rectify(run_cli, in_pdf, out_pdf, log, "--config", cfg)[0]
    assert rec["color_type"] is None
    assert "photometric_skipped" in rec["photometric_flags"]
    return _render_output(out_pdf, 0)


def _source_coords(params, width=W, height=H):
    """Map every output pixel centre back to flat-source coordinates (similarity)."""
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    x = xs + 0.5
    y = ys + 0.5
    s = float(params["scale"])
    theta = np.deg2rad(float(params["theta_deg"]))
    cos, sin = np.cos(theta), np.sin(theta)
    cx, cy = width / 2.0, height / 2.0
    qx = (x - cx - float(params["tx"])) / s
    qy = (y - cy - float(params["ty"])) / s
    u = cx + cos * qx + sin * qy
    v = cy - sin * qx + cos * qy
    return u, v


def _image_xrefs(out_pdf, index=0):
    doc = pymupdf.open(str(out_pdf))
    try:
        page = doc[index]
        result = []
        for info in page.get_images(full=True):
            xref = info[0]
            result.append(
                {
                    "xref": xref,
                    "width": info[2],
                    "height": info[3],
                    "bpc": info[4],
                    "colorspace": info[5],
                    "filter": doc.xref_get_key(xref, "Filter")[1],
                    "decode_parms": doc.xref_get_key(xref, "DecodeParms")[1],
                    "image_mask": doc.xref_get_key(xref, "ImageMask")[1],
                }
            )
        return result
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# Color type detection & log schema
# ---------------------------------------------------------------------------


def test_every_page_log_has_color_type_and_passthrough_pages_skip_photometry(
    tmp_path, run_cli
):
    from cassiopeia.synth.generator import generate_pages

    # A rectifiable flat page (boundary + sufficient text cues) that is
    # photometrically processed, unlike the vector/corrupt passthrough pages.
    mono = generate_pages(
        "similarity", 1, seed=9, width=W, height=H, content="text"
    )[0].image_rgb

    def build(doc):
        add_vector_page(doc, text="vector T9 marker")
        add_raster_page(
            doc, pattern_image(200, 200, seed=9), corrupt=True, text="corrupt T9 marker"
        )
        add_raster_page(doc, mono, page_size_pt=(W * 72.0 / DPI, H * 72.0 / DPI))

    in_pdf = tmp_path / "mixed.pdf"
    save_pdf(in_pdf, build)
    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "pages.jsonl"

    records = _rectify(run_cli, in_pdf, out_pdf, log)

    assert len(records) == 3
    for rec in records:
        assert "color_type" in rec
        assert isinstance(rec["photometric_flags"], list)
        assert "photometric" in rec["stages"]

    # Vector page: passthrough, not photometrically processed.
    assert "vector" in records[0]["flags"]
    assert records[0]["color_type"] is None
    assert "photometric_skipped" in records[0]["photometric_flags"]
    assert records[0]["stages"]["photometric"].get("skipped") is True

    # Corrupted raster page: passthrough, not photometrically processed.
    assert "corrupted" in records[1]["flags"]
    assert records[1]["color_type"] is None
    assert "photometric_skipped" in records[1]["photometric_flags"]
    assert records[1]["stages"]["photometric"].get("skipped") is True

    # Normal monochrome raster page: processed and classified.
    assert records[2]["color_type"] == "monochrome"
    assert "photometric_skipped" not in records[2]["photometric_flags"]
    assert records[2]["stages"]["photometric"].get("skipped") is not True

    out_doc = pymupdf.open(str(out_pdf))
    in_doc = pymupdf.open(str(in_pdf))
    try:
        assert len(out_doc) == 3
        # Vector and corrupt pages are still original passthrough pages.
        assert "vector T9 marker" in out_doc[0].get_text()
        assert "corrupt T9 marker" in out_doc[1].get_text()
        assert np.array_equal(render_page(out_doc, 0, 1.5), render_page(in_doc, 0, 1.5))
        assert np.array_equal(render_page(out_doc, 1, 1.5), render_page(in_doc, 1, 1.5))
    finally:
        out_doc.close()
        in_doc.close()


def test_photometric_disabled_config_keeps_pixels_and_skips(tmp_path, run_cli):
    # Edge-to-edge page: geometry reports no page boundary and passes the raster
    # through, so any pixel change here would come from the photometric stage.
    rgb = render_flat_page("color", W, H, seed=3)
    in_pdf = tmp_path / "in.pdf"
    save_pdf(in_pdf, lambda doc: add_raster_page(doc, rgb))
    cfg = tmp_path / "no_photo.toml"
    cfg.write_text("[photometric]\nenabled = false\n", encoding="utf-8")
    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "pages.jsonl"

    records = _rectify(run_cli, in_pdf, out_pdf, log, "--config", cfg)

    assert "boundary_not_found" in records[0]["flags"]
    assert records[0]["color_type"] is None
    assert "photometric_skipped" in records[0]["photometric_flags"]
    assert records[0]["stages"]["photometric"].get("skipped") is True
    input_rgb = _input_raster(in_pdf)
    rendered = render_at_image_resolution(
        pymupdf.open(str(out_pdf)), 0, input_rgb
    )
    assert np.array_equal(rendered, input_rgb)


def test_default_toml_mirrors_default_config():
    default_toml = Path(__file__).resolve().parents[1] / "config" / "default.toml"
    loaded = load_config(default_toml)
    assert loaded == DEFAULT_CONFIG
    assert "photometric" in loaded
    photometric = loaded["photometric"]
    for key in (
        "enabled",
        "color_saturation_mean_threshold",
        "background_kernel",
        "contrast_low_percentile",
        "contrast_high_percentile",
        "demoire_strength",
    ):
        assert key in photometric


# ---------------------------------------------------------------------------
# Monochrome pages
# ---------------------------------------------------------------------------


def test_monochrome_text_page_outputs_single_g4_image_with_two_levels(
    tmp_path, run_cli
):
    in_pdf, page_truth = _synth_page(tmp_path, run_cli, "text", seed=3)
    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "pages.jsonl"

    records = _rectify(run_cli, in_pdf, out_pdf, log)
    rec = records[0]
    assert rec["color_type"] == "monochrome"
    assert "binarized" in rec["photometric_flags"]
    assert "photometric_skipped" not in rec["photometric_flags"]

    images = _image_xrefs(out_pdf)
    assert len(images) == 1
    img = images[0]
    assert img["filter"] == "/CCITTFaxDecode"
    assert "/K -1" in img["decode_parms"]
    assert f"/Columns {W}" in img["decode_parms"]
    assert f"/Rows {H}" in img["decode_parms"]
    assert img["width"] == W and img["height"] == H
    assert img["bpc"] == 1
    assert img["colorspace"] == "DeviceGray"

    out_doc = pymupdf.open(str(out_pdf))
    in_doc = pymupdf.open(str(in_pdf))
    try:
        assert_rect_approx(out_doc[0].mediabox, in_doc[0].mediabox)
    finally:
        out_doc.close()
        in_doc.close()

    rendered = _render_output(out_pdf, 0)
    assert rendered.shape == (H, W, 3)
    # Monochrome output is neutral gray (all three channels equal).
    assert np.array_equal(rendered[:, :, 0], rendered[:, :, 1])
    assert np.array_equal(rendered[:, :, 0], rendered[:, :, 2])
    gray = rendered[:, :, 0]
    levels = set(np.unique(gray).tolist())
    assert levels == {0, 255}

    # Inside the page text region, binarization collapsed anti-aliased input
    # (many gray levels) into ink/paper only.
    input_rgb = _input_raster(in_pdf)
    input_gray = cv2.cvtColor(input_rgb, cv2.COLOR_RGB2GRAY)
    u, v = _source_coords(page_truth["params"])
    in_page = (u >= 0) & (u <= W) & (v >= 0) & (v <= H)
    text_zone = in_page & (v >= 0.05 * H) & (v <= 0.92 * H) & (u >= 0.02 * W) & (u <= 0.98 * W)
    assert len(np.unique(input_gray[text_zone])) > 4
    assert set(np.unique(gray[text_zone]).tolist()) == {0, 255}
    # Ink exists in the text zone and paper stays white.
    assert (gray[text_zone] == 0).sum() > 500
    assert (gray[text_zone] == 255).sum() > 10000


def test_monochrome_blank_page_outputs_g4_with_white_page(tmp_path, run_cli):
    in_pdf, page_truth = _synth_page(tmp_path, run_cli, "blank", seed=3)
    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "pages.jsonl"
    # Blank pages normally have insufficient cues (unclassified/unfold_skipped
    # -> photometric skipped per the passthrough rule). Relax the cue
    # sufficiency thresholds so the blank raster is rectified and reaches the
    # photometric stage, preserving coverage of blank-page G4 output.
    cfg = tmp_path / "blank_cues.toml"
    cfg.write_text("[cues]\nmin_text_lines = 0\nmin_text_coverage = 0.0\n", encoding="utf-8")

    rec = _rectify(run_cli, in_pdf, out_pdf, log, "--config", cfg)[0]
    assert rec["color_type"] == "monochrome"
    assert "binarized" in rec["photometric_flags"]

    images = _image_xrefs(out_pdf)
    assert len(images) == 1
    assert images[0]["filter"] == "/CCITTFaxDecode"

    gray = _render_output(out_pdf, 0)[:, :, 0]
    assert set(np.unique(gray).tolist()) <= {0, 255}
    u, v = _source_coords(page_truth["params"])
    in_page = (u >= 4) & (u <= W - 4) & (v >= 4) & (v <= H - 4)
    assert (gray[in_page] == 255).all()


def test_monochrome_photo_page_is_mrc_grayscale_plus_g4_stencil(tmp_path, run_cli):
    in_pdf, page_truth = _synth_page(tmp_path, run_cli, "photo", seed=3)
    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "pages.jsonl"

    rec = _rectify(run_cli, in_pdf, out_pdf, log)[0]
    assert rec["color_type"] == "monochrome"
    assert "mrc" in rec["photometric_flags"]
    assert "binarized" in rec["photometric_flags"]
    assert "photometric_skipped" not in rec["photometric_flags"]
    stats = rec["stages"]["photometric"]
    assert stats.get("image_region_fraction", 0) > 0.15

    images = _image_xrefs(out_pdf)
    g4 = [img for img in images if img["filter"] == "/CCITTFaxDecode"]
    flate = [img for img in images if img["filter"] == "/FlateDecode"]
    assert len(g4) == 1 and len(flate) == 1
    for img in images:
        assert img["width"] == W and img["height"] == H
    assert "/K -1" in g4[0]["decode_parms"]
    assert g4[0]["image_mask"] == "true"
    assert flate[0]["colorspace"] == "DeviceGray"
    assert flate[0]["bpc"] == 8

    rendered = _render_output(out_pdf, 0)
    assert rendered.shape == (H, W, 3)
    assert np.array_equal(rendered[:, :, 0], rendered[:, :, 1])
    assert np.array_equal(rendered[:, :, 0], rendered[:, :, 2])
    out_gray = rendered[:, :, 0]

    geom_rgb = _render_geometry_only(tmp_path, run_cli, in_pdf)
    input_gray = cv2.cvtColor(geom_rgb, cv2.COLOR_RGB2GRAY)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    u, v = xs + 0.5, ys + 0.5
    in_page = (u >= 0) & (u <= W) & (v >= 0) & (v <= H)

    # Text region: exactly two gray levels (0 ink, 255 paper), while the
    # rectified pre-photometric page was anti-aliased with several levels.
    text_zone = (
        in_page
        & (v >= 0.05 * H)
        & (v <= 0.46 * H)
        & (u >= 0.02 * W)
        & (u <= 0.98 * W)
    )
    assert len(np.unique(input_gray[text_zone])) > 4
    assert set(np.unique(out_gray[text_zone]).tolist()) == {0, 255}

    # Photo (halftone/continuous-tone) region: grayscale preserved with many
    # distinct levels.
    photo_zone = (
        in_page
        & (u >= 0.08 * W + 8)
        & (u <= 0.92 * W - 8)
        & (v >= 0.48 * H + 8)
        & (v <= 0.94 * H - 8)
    )
    photo_levels = np.unique(out_gray[photo_zone])
    assert len(photo_levels) >= 8
    # The image region's grayscale is preserved bit-for-bit from the geometry
    # stage output (photometric must not alter image-region pixels).
    assert np.array_equal(out_gray[photo_zone], input_gray[photo_zone])

    # Geometry unchanged: same MediaBox and image dims.
    out_doc = pymupdf.open(str(out_pdf))
    in_doc = pymupdf.open(str(in_pdf))
    try:
        assert_rect_approx(out_doc[0].mediabox, in_doc[0].mediabox)
    finally:
        out_doc.close()
        in_doc.close()


# ---------------------------------------------------------------------------
# Color pages
# ---------------------------------------------------------------------------


def test_color_page_flattens_yellowed_background_and_uses_flate(tmp_path, run_cli):
    in_pdf, page_truth = _synth_page(tmp_path, run_cli, "color", seed=3)
    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "pages.jsonl"

    rec = _rectify(run_cli, in_pdf, out_pdf, log)[0]
    assert rec["color_type"] == "color"
    assert "photometric_skipped" not in rec["photometric_flags"]
    assert "jpeg_encoded" not in rec["photometric_flags"]
    assert "demoire_applied" not in rec["photometric_flags"]
    stats = rec["stages"]["photometric"]
    assert stats["saturation_mean"] > 20.0

    images = _image_xrefs(out_pdf)
    assert len(images) == 1
    img = images[0]
    assert img["filter"] == "/FlateDecode"
    assert img["colorspace"] == "DeviceRGB"
    assert img["width"] == W and img["height"] == H

    out_doc = pymupdf.open(str(out_pdf))
    in_doc = pymupdf.open(str(in_pdf))
    try:
        assert_rect_approx(out_doc[0].mediabox, in_doc[0].mediabox)
    finally:
        out_doc.close()
        in_doc.close()

    rendered = _render_output(out_pdf, 0)
    assert rendered.shape == (H, W, 3)
    geom_rgb = _render_geometry_only(tmp_path, run_cli, in_pdf)
    input_gray = cv2.cvtColor(geom_rgb, cv2.COLOR_RGB2GRAY)
    out_gray = cv2.cvtColor(rendered, cv2.COLOR_RGB2GRAY)

    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    u, v = xs + 0.5, ys + 0.5
    in_page = (u >= 0) & (u <= W) & (v >= 0) & (v <= H)
    # Paper margins away from text lines.
    paper_zone = in_page & (
        ((u >= 0.03 * W) & (u <= 0.07 * W) & (v >= 0.05 * H) & (v <= 0.90 * H))
        | ((u >= 0.94 * W) & (u <= 0.97 * W) & (v >= 0.05 * H) & (v <= 0.90 * H))
        | ((v >= 0.87 * H) & (v <= 0.97 * H) & (u >= 0.05 * W) & (u <= 0.95 * W))
    )
    # Input paper is yellowed (well below white); output paper is near white.
    input_paper = geom_rgb[paper_zone].reshape(-1, 3).astype(np.float64)
    output_paper = rendered[paper_zone].reshape(-1, 3).astype(np.float64)
    assert input_paper.mean(axis=0).mean() < 210.0
    assert output_paper.mean(axis=0).min() >= 245.0
    # Background color cast removed: channel means near each other.
    assert float(np.ptp(output_paper.mean(axis=0))) < 8.0

    # Text is still dark and text geometry is unchanged (ink masks coincide).
    text_zone = in_page & (v >= 0.05 * H) & (v <= 0.86 * H)
    assert out_gray[text_zone].min() < 60
    in_ink = input_gray < 110
    out_ink = out_gray < 110
    assert (out_ink[text_zone]).sum() > 500
    inter = np.logical_and(in_ink[text_zone], out_ink[text_zone]).sum()
    union = np.logical_or(in_ink[text_zone], out_ink[text_zone]).sum()
    assert inter / union > 0.8


def test_jpeg_option_uses_dct_for_color_pages_only(tmp_path, run_cli):
    in_pdf, _ = _synth_page(tmp_path, run_cli, "color")
    out_pdf = tmp_path / "out_jpeg.pdf"
    log = tmp_path / "pages.jsonl"

    rec = _rectify(run_cli, in_pdf, out_pdf, log, "--jpeg", "95")[0]
    assert rec["color_type"] == "color"
    assert "jpeg_encoded" in rec["photometric_flags"]

    images = _image_xrefs(out_pdf)
    assert len(images) == 1
    assert images[0]["filter"] == "/DCTDecode"
    assert images[0]["width"] == W and images[0]["height"] == H

    rendered = _render_output(out_pdf, 0)
    assert rendered.shape == (H, W, 3)
    # Still near-white background after JPEG at quality 95.
    assert rendered[:, :, :].max() >= 240
    bright = rendered[rendered.min(axis=2) > 200]
    assert bright.mean() >= 240.0

    # --jpeg on a monochrome text page is accepted and does not JPEG-encode.
    text_in, _ = _synth_page(tmp_path, run_cli, "text", name="synth_text_jpeg")
    text_out = tmp_path / "out_text_jpeg.pdf"
    text_log = tmp_path / "text.jsonl"
    rec = _rectify(run_cli, text_in, text_out, text_log, "--jpeg", "95")[0]
    assert rec["color_type"] == "monochrome"
    assert "jpeg_encoded" not in rec["photometric_flags"]
    images = _image_xrefs(text_out)
    assert len(images) == 1
    assert images[0]["filter"] == "/CCITTFaxDecode"


@pytest.mark.parametrize("bad_quality", ["0", "101", "abc", "-5"])
def test_invalid_jpeg_quality_is_rejected(tmp_path, run_cli, bad_quality):
    in_pdf, _ = _synth_page(tmp_path, run_cli, "color")
    out_pdf = tmp_path / "bad.pdf"
    log = tmp_path / "bad.jsonl"
    result = run_cli("rectify", in_pdf, "-o", out_pdf, "--log", log, "--jpeg", bad_quality)
    assert result.returncode != 0
    assert not out_pdf.exists()
    assert "Traceback" not in result.stderr


def test_demoire_flag_is_recorded_and_only_changes_output_when_enabled(
    tmp_path, run_cli
):
    in_pdf, _ = _synth_page(tmp_path, run_cli, "color")

    off_log = tmp_path / "off.jsonl"
    off_pdf_1 = tmp_path / "off1.pdf"
    rec_off = _rectify(run_cli, in_pdf, off_pdf_1, off_log)[0]
    assert rec_off["color_type"] == "color"
    assert "demoire_applied" not in rec_off["photometric_flags"]

    off_pdf_2 = tmp_path / "off2.pdf"
    _rectify(run_cli, in_pdf, off_pdf_2, tmp_path / "off2.jsonl")
    off1 = _render_output(off_pdf_1, 0)
    off2 = _render_output(off_pdf_2, 0)
    assert np.array_equal(off1, off2)

    on_log = tmp_path / "on.jsonl"
    on_pdf = tmp_path / "on.pdf"
    rec_on = _rectify(run_cli, in_pdf, on_pdf, on_log, "--demoire")[0]
    assert rec_on["color_type"] == "color"
    assert "demoire_applied" in rec_on["photometric_flags"]
    assert rec_on["stages"]["photometric"].get("demoire") is True
    on = _render_output(on_pdf, 0)
    assert on.shape == off1.shape
    assert not np.array_equal(on, off1)

    # Demoire still leaves the paper near white.
    bright = on[on.min(axis=2) > 200]
    assert bright.mean() >= 240.0
