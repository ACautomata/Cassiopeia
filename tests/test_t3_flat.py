"""Behavior tests for T3 planar page perspective rectification (CLI seam A)."""

from __future__ import annotations

import base64
import io
import json
import math
import tomllib
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image

from cassiopeia.config import DEFAULT_CONFIG
from cassiopeia.synth import Deformation, FlatPageRenderer, SynthPageGenerator
from pdf_helpers import (
    add_raster_page,
    assert_rect_approx,
    read_log,
    render_at_image_resolution,
    save_pdf,
)

W, H = 480, 640
BG = np.array([32, 32, 32], dtype=np.int16)
REPO_ROOT = Path(__file__).resolve().parents[1]


def _default_config():
    return tomllib.loads((REPO_ROOT / "config" / "default.toml").read_text(encoding="utf-8"))


DEFAULT_CFG = _default_config()
MIN_RECT = float(DEFAULT_CFG["geometry"]["min_rectangularity"])
MAX_RESIDUAL = float(DEFAULT_CFG["boundary"]["max_quad_residual"])
BG_TOL = int(DEFAULT_CFG["boundary"]["background_tolerance"])


def _no_photometric_config(tmp_path):
    """Config with the T9 photometric stage disabled.

    T3 tests isolate the geometry stage: pixel-exact single-resample and
    pass-through assertions must not be altered by photometric tone mapping.
    """
    path = tmp_path / "no_photometric.toml"
    path.write_text("[photometric]\nenabled = false\n", encoding="utf-8")
    return path


def _decode_png_b64(b64: str) -> np.ndarray:
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _blurred_nrms(candidate: np.ndarray, reference: np.ndarray, sigma: float = 2.0) -> float:
    """Normalized RMS difference after low-pass filtering out resampling edge noise.

    The synth pages are rendered through one bilinear deformation; rectifying them
    adds a second resampling so pixel-exact equality with the flat source is not
    attainable (sharp ink edges differ by tens of levels).  A moderate Gaussian
    low-pass removes that sub-pixel edge noise while keeping any real geometric
    misalignment (translation/rotation/scale of the whole page) strongly visible.
    """
    a = cv2.GaussianBlur(candidate, (0, 0), sigma).astype(np.float64)
    b = cv2.GaussianBlur(reference, (0, 0), sigma).astype(np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)) / (np.std(b) + 1e-9))


def _independent_rectangularity(rgb: np.ndarray, bg=BG, tol=BG_TOL) -> float:
    """Measure how rectangular the page boundary is directly from an output image.

    Independent of production code: pixels matching the known dark-gray canvas
    background are excluded; the largest remaining component is the page.  The
    score is area fill of its bounding box, convex-hull solidity and a four-corner
    fit quality, all ~1.0 for an axis-aligned rectangular page that fills the
    output frame (and lower if gray wedges/slivers or a rotated boundary remain).
    """
    img16 = rgb.astype(np.int16)
    mask = (np.max(np.abs(img16 - bg.reshape(1, 1, 3)), axis=2) > tol).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return 0.0
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = (labels == idx).astype(np.uint8)
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0
    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    if area <= 0:
        return 0.0
    x, y, w, h = cv2.boundingRect(cnt)
    bbox_fill = area / float(w * h) if w * h > 0 else 0.0
    hull_area = cv2.contourArea(cv2.convexHull(cnt))
    solidity = area / hull_area if hull_area > 0 else 0.0
    # Four-corner fit residual of the contour.
    hull = cv2.convexHull(cnt)
    perim = cv2.arcLength(hull, True)
    quad = None
    for factor in np.linspace(0.001, 0.05, 60):
        approx = cv2.approxPolyDP(hull, float(factor) * perim, True)
        if len(approx) == 4:
            quad = approx.reshape(4, 2).astype(float)
            break
        if len(approx) < 4:
            break
    if quad is not None:
        pts = cnt.reshape(-1, 2).astype(float)
        dists = []
        for k in range(4):
            a = quad[k]
            b = quad[(k + 1) % 4]
            d = b - a
            l2 = float(d @ d)
            if l2 <= 0:
                continue
            t = np.clip(((pts - a) @ d) / l2, 0.0, 1.0)
            proj = a + t[:, None] * d[None, :]
            dists.append(np.linalg.norm(pts - proj, axis=1))
        if dists:
            dmin = np.min(np.stack(dists, axis=1), axis=1)
            qarea = 0.5 * abs(
                sum(
                    quad[i, 0] * quad[(i + 1) % 4, 1] - quad[(i + 1) % 4, 0] * quad[i, 1]
                    for i in range(4)
                )
            )
            residual = float(np.sqrt(np.mean(dmin**2)) / math.sqrt(max(qarea, 1.0)))
            quad_quality = math.exp(-residual / 0.05)
        else:
            quad_quality = 0.0
    else:
        quad_quality = 0.0
    return float(bbox_fill * solidity * quad_quality)


# ---------------------------------------------------------------------------
# Single-resampling reference helpers (independent analytic bilinear sampler)
# ---------------------------------------------------------------------------


def _homography_4pt(src, dst):
    rows = []
    rhs = []
    for (u, v), (x, y) in zip(src, dst):
        rows.append([u, v, 1.0, 0.0, 0.0, 0.0, -u * x, -v * x])
        rhs.append(x)
        rows.append([0.0, 0.0, 0.0, u, v, 1.0, -u * y, -v * y])
        rhs.append(y)
    h = np.linalg.solve(np.asarray(rows, float), np.asarray(rhs, float))
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]])


def _bilinear_sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    bot = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def _analytic_single_resample(img_rgb, quad, out_w, out_h):
    """Exact one-step bilinear resample mapping continuous quad -> output rectangle."""
    dst = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], float)
    m = _homography_4pt(np.asarray(quad, float), dst)  # continuous src -> dst
    minv = np.linalg.inv(m)
    xs = np.arange(out_w, dtype=float) + 0.5
    ys = np.arange(out_h, dtype=float) + 0.5
    gx, gy = np.meshgrid(xs, ys)
    den = minv[2, 0] * gx + minv[2, 1] * gy + minv[2, 2]
    u = (minv[0, 0] * gx + minv[0, 1] * gy + minv[0, 2]) / den
    v = (minv[1, 0] * gx + minv[1, 1] * gy + minv[1, 2]) / den
    # Continuous coordinates have pixel centres at i + 0.5; array coords at i.
    return _bilinear_sample(img_rgb.astype(np.float32), u - 0.5, v - 0.5)


def _double_resample_baseline(img_rgb, quad):
    """A deliberately two-pass resample: warp to quad bbox size, then resize."""
    quad = np.asarray(quad, float)
    w = np.linalg.norm(quad[1] - quad[0])
    h = np.linalg.norm(quad[3] - quad[0])
    iw, ih = int(round(w)), int(round(h))
    src = quad - 0.5
    dst = np.array(
        [[-0.5, -0.5], [iw - 0.5, -0.5], [iw - 0.5, ih - 0.5], [-0.5, ih - 0.5]]
    )
    m = _homography_4pt(src, dst)
    mid = cv2.warpPerspective(
        img_rgb, m, (iw, ih), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return cv2.resize(mid, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)


def _control_point_deviation(truth_page: dict, quad) -> tuple[float, float]:
    """Geometric error (px) of the rectified page vs the truth deformation field.

    Truth grid points map source (u,v) -> input image (x,y).  Applying the
    logged rectification quad -> output rectangle [0,W]x[0,H] to (x,y) must send
    them back to (u,v).  Returns (RMS, max) error in output pixels.
    """
    field = truth_page["deformation_field"]
    gx = np.asarray(field["grid_x"], dtype=float)
    gy = np.asarray(field["grid_y"], dtype=float)
    gu = np.asarray(field["grid_u"], dtype=float)[None, :] * np.ones_like(gx)
    gv = np.asarray(field["grid_v"], dtype=float)[:, None] * np.ones_like(gx)
    dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], dtype=float)
    m = _homography_4pt(np.asarray(quad, dtype=float), dst)
    den = m[2, 0] * gx + m[2, 1] * gy + m[2, 2]
    ou = (m[0, 0] * gx + m[0, 1] * gy + m[0, 2]) / den
    ov = (m[1, 0] * gx + m[1, 1] * gy + m[1, 2]) / den
    err = np.hypot(ou - gu, ov - gv)
    return float(np.sqrt(np.mean(err**2))), float(err.max())


# ---------------------------------------------------------------------------
# Acceptance tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["similarity", "homography"])
@pytest.mark.parametrize("seed,pages", [(3, 5), (11, 5)])
def test_flat_families_rectify_to_truth_source_with_high_rectangularity(
    tmp_path, run_cli, family, seed, pages
):
    in_pdf = tmp_path / "in.pdf"
    truth_path = tmp_path / "truth.json"
    result = run_cli(
        "synth",
        "--family",
        family,
        "--pages",
        str(pages),
        "--seed",
        str(seed),
        "-o",
        in_pdf,
        "--truth",
        truth_path,
    )
    assert result.returncode == 0, result.stderr
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    assert len(truth["pages"]) == pages

    out_pdf = tmp_path / "out.pdf"
    log_path = tmp_path / "pages.jsonl"
    result = run_cli(
        "rectify",
        in_pdf,
        "-o",
        out_pdf,
        "--log",
        log_path,
        "--config",
        _no_photometric_config(tmp_path),
    )
    assert result.returncode == 0, result.stderr

    records = read_log(log_path)
    assert len(records) == pages
    in_doc = pymupdf.open(str(in_pdf))
    out_doc = pymupdf.open(str(out_pdf))
    assert len(out_doc) == pages

    nrms_values = []
    input_nrms_values = []
    for i, (rec, truth_page) in enumerate(zip(records, truth["pages"])):
        assert rec["page_index"] == i
        assert rec["flags"] == []
        assert rec["error"] is None
        assert rec["deformation_class"] == "flat"

        residual = rec["boundary_quad_residual"]
        assert isinstance(residual, (int, float))
        assert 0.0 <= float(residual) <= MAX_RESIDUAL

        rect_logged = rec["boundary_rectangularity"]
        assert isinstance(rect_logged, (int, float))
        assert float(rect_logged) >= MIN_RECT

        source = _decode_png_b64(truth_page["source_png_base64"])
        assert source.shape == (H, W, 3)
        assert_rect_approx(out_doc[i].mediabox, in_doc[i].mediabox)
        imgs = out_doc[i].get_images(full=True)
        assert len(imgs) == 1
        assert imgs[0][2] == W and imgs[0][3] == H
        assert out_doc.xref_get_key(imgs[0][0], "Filter")[1] == "/FlateDecode"

        # Render the output page back at raster resolution.
        restored = render_at_image_resolution(out_doc, i, source)
        assert restored.shape == source.shape

        # Independent output-boundary rectangularity (from output pixels only).
        rect_measured = _independent_rectangularity(restored)
        assert rect_measured >= MIN_RECT, (
            f"{family} seed={seed} page={i}: measured rectangularity {rect_measured:.4f}"
        )

        # Rectified page matches the truth flat source.
        nrms = _blurred_nrms(restored, source)
        nrms_values.append(nrms)
        assert nrms <= 0.16, (
            f"{family} seed={seed} page={i}: normalized RMS to truth {nrms:.4f}"
        )
        # Geometric control-point deviation from the truth deformation field.
        quad = rec["stages"]["geometry"]["quad"]
        cp_rms, cp_max = _control_point_deviation(truth_page, quad)
        assert cp_rms <= 1.0, (
            f"{family} seed={seed} page={i}: control-point RMS {cp_rms:.3f} px"
        )
        assert cp_max <= 2.0, (
            f"{family} seed={seed} page={i}: max control-point error {cp_max:.3f} px"
        )

        # Sanity: the un-rectified input page is far from the truth source.
        deformed = render_at_image_resolution(in_doc, i, source)
        input_nrms_values.append(_blurred_nrms(deformed, source))

    assert np.mean(nrms_values) <= 0.09
    assert min(input_nrms_values) > 1.0, "truth comparison metric is not sensitive"
    out_doc.close()
    in_doc.close()


def test_rectification_resamples_exactly_once(tmp_path, run_cli):
    """A rotated/scaled high-frequency page must equal one analytic bilinear warp.

    The input page is a known checkerboard rendered through a known similarity
    deformation.  The log exposes the homography stage's detected quad; from it
    the test computes an exact one-step bilinear resample of the input pixels
    (independent numpy sampler).  A pipeline that resamples twice (e.g. rectifies
    to an intermediate grid and resizes again) blurs the checker and deviates
    dramatically, which the double-resample baseline assertion verifies.
    """
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:H, 0:W]
    checker = np.empty((H, W, 3), dtype=np.uint8)
    checker[((xx // 6 + yy // 6) % 2) == 0] = 240
    checker[((xx // 6 + yy // 6) % 2) == 1] = 70
    checker[100:120, 50:400] = 20  # dark ink block away from the page edge
    params = {"scale": 0.86, "theta_deg": 6.0, "tx": -5.0, "ty": 7.0}
    deformation = Deformation("similarity", params, W, H)
    deformed = deformation.render(checker)
    assert not np.array_equal(deformed, checker)

    in_pdf = tmp_path / "rotated.pdf"
    save_pdf(in_pdf, lambda doc: add_raster_page(doc, deformed))
    out_pdf = tmp_path / "out.pdf"
    log_path = tmp_path / "pages.jsonl"

    result = run_cli(
        "rectify",
        in_pdf,
        "-o",
        out_pdf,
        "--log",
        log_path,
        "--config",
        _no_photometric_config(tmp_path),
    )
    assert result.returncode == 0, result.stderr

    rec = read_log(log_path)[0]
    # The checkerboard has no text cues (T7: insufficient cues -> unclassified)
    # but a boundary is found, so the homography fallback still rectifies it.
    assert rec["deformation_class"] in ("flat", "unclassified")
    quad = np.asarray(rec["stages"]["geometry"]["quad"], dtype=float)
    assert quad.shape == (4, 2)

    # Detected quad agrees with the known deformation's true page corners.
    corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    tx, ty = deformation.forward(corners[:, 0], corners[:, 1])
    truth_quad = np.stack([tx, ty], axis=1)
    # Match by nearest corner distance (ordering is TL,TR,BR,BL for both).
    assert float(np.max(np.abs(quad - truth_quad))) <= 1.0

    out_doc = pymupdf.open(str(out_pdf))
    restored = render_at_image_resolution(out_doc, 0, checker)

    single_ref = _analytic_single_resample(deformed, quad, W, H)
    diff = np.abs(restored.astype(np.float64) - single_ref)
    assert float(diff.mean()) <= 0.5, f"mean single-resample deviation {diff.mean():.3f}"
    assert float(diff.max()) <= 2.0, f"max single-resample deviation {diff.max():.3f}"

    # The same comparison sharply distinguishes a two-pass resample.
    double = _double_resample_baseline(deformed, quad)
    diff_double = np.abs(double.astype(np.float64) - single_ref)
    assert float(diff_double.mean()) > 2.0
    restored_vs_double = np.abs(restored.astype(np.float64) - double.astype(np.float64))
    assert float(restored_vs_double.mean()) > 2.0
    out_doc.close()


def test_pages_without_page_boundary_pass_through_with_flag(tmp_path, run_cli):
    white = np.full((H, W, 3), 250, dtype=np.uint8)
    mid_gray = np.full((H, W, 3), 128, dtype=np.uint8)
    edge_to_edge_text = FlatPageRenderer().render("text", W, H, seed=5)
    edge_to_edge_photo = FlatPageRenderer().render("photo", W, H, seed=6)
    edge_to_edge_color = FlatPageRenderer().render("color", W, H, seed=7)
    images = [
        white,
        mid_gray,
        edge_to_edge_text,
        edge_to_edge_photo,
        edge_to_edge_color,
    ]

    in_pdf = tmp_path / "no_boundary.pdf"
    save_pdf(in_pdf, lambda doc: [add_raster_page(doc, img) for img in images])
    out_pdf = tmp_path / "out.pdf"
    log_path = tmp_path / "pages.jsonl"

    result = run_cli(
        "rectify",
        in_pdf,
        "-o",
        out_pdf,
        "--log",
        log_path,
        "--config",
        _no_photometric_config(tmp_path),
    )
    assert result.returncode == 0, result.stderr

    records = read_log(log_path)
    assert len(records) == len(images)
    out_doc = pymupdf.open(str(out_pdf))
    in_doc = pymupdf.open(str(in_pdf))
    assert len(out_doc) == len(images)
    for i, (rec, img) in enumerate(zip(records, images)):
        assert rec["page_index"] == i
        assert "boundary_not_found" in rec["flags"]
        # T7: borderless pages with text cues classify flat (passthrough because
        # no boundary); pages without cues classify unclassified + low_confidence.
        assert rec["deformation_class"] in ("flat", "unclassified")
        if rec["deformation_class"] == "unclassified":
            assert "low_confidence" in rec["flags"]
        else:
            assert rec["flags"] == ["boundary_not_found"]
        assert rec["boundary_quad_residual"] is None
        assert rec["boundary_rectangularity"] is None
        assert rec["error"] is None
        assert rec["stages"]["geometry"]["boundary_found"] is False
        # Original pixels pass through unchanged.
        restored = render_at_image_resolution(out_doc, i, img)
        assert np.array_equal(restored, img), f"page {i} pixels changed"
        assert_rect_approx(out_doc[i].mediabox, in_doc[i].mediabox)
        imgs = out_doc[i].get_images(full=True)
        assert len(imgs) == 1
        assert out_doc.xref_get_key(imgs[0][0], "Filter")[1] == "/FlateDecode"
    out_doc.close()
    in_doc.close()


def test_borderless_flat_page_skips_photometry_under_default_config(tmp_path, run_cli):
    edge_to_edge_text = FlatPageRenderer().render("text", W, H, seed=5)
    in_pdf = tmp_path / "borderless_text.pdf"
    save_pdf(in_pdf, lambda doc: add_raster_page(doc, edge_to_edge_text))
    out_pdf = tmp_path / "out.pdf"
    log_path = tmp_path / "pages.jsonl"
    result = run_cli("rectify", in_pdf, "-o", out_pdf, "--log", log_path)
    assert result.returncode == 0, result.stderr
    rec = read_log(log_path)[0]
    assert rec["deformation_class"] == "flat"
    assert "boundary_not_found" in rec["flags"]
    assert rec["color_type"] is None
    assert "photometric_skipped" in rec["photometric_flags"]
    assert rec["stages"]["photometric"].get("skipped") is True
    out_doc = pymupdf.open(str(out_pdf))
    restored = render_at_image_resolution(out_doc, 0, edge_to_edge_text)
    out_doc.close()
    assert np.array_equal(restored, edge_to_edge_text)


def test_mixed_flat_and_borderless_pages_log_independently(tmp_path, run_cli):
    pages = SynthPageGenerator().generate("similarity", 2, seed=21, content="text")
    flat_image = pages[0].image_rgb
    borderless = FlatPageRenderer().render("text", W, H, seed=9)

    def build(doc):
        add_raster_page(doc, flat_image)
        add_raster_page(doc, borderless)
        add_raster_page(doc, pages[1].image_rgb)

    in_pdf = tmp_path / "mixed.pdf"
    save_pdf(in_pdf, build)
    out_pdf = tmp_path / "out.pdf"
    log_path = tmp_path / "pages.jsonl"
    result = run_cli(
        "rectify",
        in_pdf,
        "-o",
        out_pdf,
        "--log",
        log_path,
        "--config",
        _no_photometric_config(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    records = read_log(log_path)
    assert len(records) == 3
    assert records[0]["deformation_class"] == "flat"
    assert "boundary_not_found" not in records[0]["flags"]
    assert records[1]["flags"] == ["boundary_not_found"]
    assert records[1]["deformation_class"] == "flat"
    assert records[2]["deformation_class"] == "flat"
    assert "boundary_not_found" not in records[2]["flags"]

    out_doc = pymupdf.open(str(out_pdf))
    restored_mid = render_at_image_resolution(out_doc, 1, borderless)
    assert np.array_equal(restored_mid, borderless)
    out_doc.close()


def test_geometry_thresholds_are_configurable(tmp_path, run_cli):
    syn = SynthPageGenerator().generate("similarity", 1, seed=4, content="text")[0]
    in_pdf = tmp_path / "in.pdf"
    save_pdf(in_pdf, lambda doc: add_raster_page(doc, syn.image_rgb))
    out_pdf = tmp_path / "out.pdf"
    log_path = tmp_path / "pages.jsonl"
    config_path = tmp_path / "tight.toml"
    config_path.write_text(
        f"[boundary]\nmax_quad_residual = 0.0001\n\n[geometry]\nmin_rectangularity = 0.99\n"
        "\n[photometric]\nenabled = false\n",
        encoding="utf-8",
    )
    result = run_cli(
        "rectify", in_pdf, "-o", out_pdf, "--log", log_path, "--config", config_path
    )
    assert result.returncode == 0, result.stderr
    rec = read_log(log_path)[0]
    # The flat page's boundary residual exceeds the tightened threshold, so it is
    # treated as "boundary not found" and passed through pixel-identically.
    assert "boundary_not_found" in rec["flags"]
    assert rec["deformation_class"] == "flat"
    out_doc = pymupdf.open(str(out_pdf))
    restored = render_at_image_resolution(out_doc, 0, syn.image_rgb)
    assert np.array_equal(restored, syn.image_rgb)
    out_doc.close()


def test_repo_default_toml_contains_geometry_and_boundary_defaults():
    cfg = _default_config()
    assert cfg["boundary"] == DEFAULT_CONFIG["boundary"]
    assert cfg["geometry"] == DEFAULT_CONFIG["geometry"]
    assert cfg["boundary"]["min_page_area_fraction"] > 0
    assert cfg["boundary"]["max_quad_residual"] > 0
    assert 0 < cfg["geometry"]["min_rectangularity"] <= 1
