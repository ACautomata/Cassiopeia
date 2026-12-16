"""Behavior tests for the T2 synthetic deformation CLI (`cassiopeia synth`)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image

from cassiopeia.synth import FAMILIES, SynthGenerator, SynthPageGenerator

W, H = 480, 640
DPI = 300.0


def _decode_png(b64: str) -> np.ndarray:
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _run_synth(run_cli, tmp_path, *args, name="run"):
    out_pdf = tmp_path / f"{name}.pdf"
    truth = tmp_path / f"{name}.truth.json"
    result = run_cli("synth", *args, "-o", out_pdf, "--truth", truth)
    return result, out_pdf, truth


@pytest.mark.parametrize("family", FAMILIES)
def test_each_family_cli_generates_three_page_pdf_and_truth(tmp_path, run_cli, family):
    result, out_pdf, truth_path = _run_synth(
        run_cli, tmp_path, "--family", family, "--pages", "3", "--seed", "11"
    )
    assert result.returncode == 0, result.stderr
    assert out_pdf.exists() and truth_path.exists()

    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    assert truth["version"] == 1
    assert truth["seed"] == 11
    assert truth["families"] == [family]
    assert len(truth["pages"]) == 3

    doc = pymupdf.open(str(out_pdf))
    assert len(doc) == 3
    expected_rect = (W * 72.0 / DPI, H * 72.0 / DPI)
    param_set = []
    for i, (page, rec) in enumerate(zip(doc, truth["pages"])):
        assert rec["page_index"] == i
        assert rec["family"] == family
        assert rec["content"] == "text"
        assert rec["width_px"] == W and rec["height_px"] == H
        assert np.allclose(rec["media_box_pt"], [0.0, 0.0, *expected_rect], atol=1e-3)
        assert isinstance(rec["params"], dict) and rec["params"]
        param_set.append(json.dumps(rec["params"], sort_keys=True))

        # PDF page geometry and embedded Flate image.
        assert abs(page.mediabox.width - expected_rect[0]) < 1e-3
        assert abs(page.mediabox.height - expected_rect[1]) < 1e-3
        imgs = page.get_images(full=True)
        assert len(imgs) == 1
        assert imgs[0][2] == W and imgs[0][3] == H
        xref = imgs[0][0]
        assert doc.xref_get_key(xref, "Filter")[1] == "/FlateDecode"
        assert page.get_text().strip() == ""

        # Truth deformation field.
        field = rec["deformation_field"]
        assert field["step"] > 0
        assert "grid_x" in field and "grid_y" in field
        gx = np.asarray(field["grid_x"], dtype=float)
        gy = np.asarray(field["grid_y"], dtype=float)
        assert gx.ndim == 2 and gx.shape == gy.shape
        assert gx.shape[0] == len(field["grid_v"])
        assert gx.shape[1] == len(field["grid_u"])
        assert np.isfinite(gx).all() and np.isfinite(gy).all()

        # Truth flat source PNG.
        src = _decode_png(rec["source_png_base64"])
        assert src.shape == (H, W, 3)
        gray = src.mean(axis=2)
        ink_rows = np.where((gray < 128).any(axis=1))[0]
        assert len(ink_rows) > 0
        # >= 5 distinct text lines: contiguous row bands containing ink.
        bands = 1 + int(np.count_nonzero(np.diff(ink_rows) > 1))
        assert bands >= 5
        # Page background is light paper and ink is dark.
        assert gray.min() < 80 and np.median(gray) > 200

    # Different pages of the same family get different sampled parameters.
    assert len(set(param_set)) >= 2
    doc.close()


def test_family_all_pages_six_cycles_all_families(tmp_path, run_cli):
    result, out_pdf, truth_path = _run_synth(
        run_cli, tmp_path, "--family", "all", "--pages", "6", "--seed", "5"
    )
    assert result.returncode == 0, result.stderr
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    assert [p["family"] for p in truth["pages"]] == list(FAMILIES)
    assert truth["families"] == list(FAMILIES)
    doc = pymupdf.open(str(out_pdf))
    assert len(doc) == 6
    doc.close()


def test_comma_separated_family_list_cycles(tmp_path, run_cli):
    result, out_pdf, truth_path = _run_synth(
        run_cli, tmp_path, "--family", "cylinder,cone", "--pages", "4", "--seed", "2"
    )
    assert result.returncode == 0, result.stderr
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    assert [p["family"] for p in truth["pages"]] == [
        "cylinder",
        "cone",
        "cylinder",
        "cone",
    ]
    doc = pymupdf.open(str(out_pdf))
    assert len(doc) == 4
    doc.close()


@pytest.mark.parametrize("kind", ["blank", "photo", "color"])
def test_content_kinds_via_cli(tmp_path, run_cli, kind):
    result, out_pdf, truth_path = _run_synth(
        run_cli,
        tmp_path,
        "--family",
        "similarity",
        "--pages",
        "1",
        "--seed",
        "3",
        "--content",
        kind,
    )
    assert result.returncode == 0, result.stderr
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    rec = truth["pages"][0]
    assert rec["content"] == kind
    src = _decode_png(rec["source_png_base64"])
    assert src.shape == (H, W, 3)
    gray = src.mean(axis=2)

    if kind == "blank":
        assert src.min() >= 240, "blank page must contain no ink"
    elif kind == "photo":
        # Upper part contains text ink; lower part is a multi-level photo region.
        assert (gray[: int(H * 0.4)] < 120).any()
        lower = gray[int(H * 0.55) :, :]
        assert len(np.unique(np.round(lower).astype(int))) >= 50
        assert lower.mean() < 245 and lower.mean() > 20
    elif kind == "color":
        means = src.reshape(-1, 3).mean(axis=0)
        # Yellowed paper: R > G > B, clearly not neutral.
        assert means[0] > means[1] > means[2]
        assert means[0] - means[2] > 30
        assert means[0] < 245
        # Dark text ink present.
        assert (gray < 90).mean() > 0.005
        # Mildly uneven background (gradient/vignette).
        corners = np.array(
            [
                src[10:30, 10:30].mean(),
                src[10:30, W - 30 : W - 10].mean(),
                src[H - 30 : H - 10, 10:30].mean(),
                src[H - 30 : H - 10, W - 30 : W - 10].mean(),
            ]
        )
        assert corners.std() > 1.0 or np.abs(corners.max() - corners.min()) > 3.0
    assert out_pdf.exists()


def test_content_mixed_cycles_kinds(tmp_path, run_cli):
    result, out_pdf, truth_path = _run_synth(
        run_cli,
        tmp_path,
        "--family",
        "all",
        "--pages",
        "4",
        "--seed",
        "9",
        "--content",
        "mixed",
    )
    assert result.returncode == 0, result.stderr
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    assert [p["content"] for p in truth["pages"]] == [
        "text",
        "blank",
        "photo",
        "color",
    ]


def test_blank_content_has_no_text_ink_in_pdf_image(tmp_path, run_cli):
    result, out_pdf, truth_path = _run_synth(
        run_cli,
        tmp_path,
        "--family",
        "similarity",
        "--pages",
        "2",
        "--seed",
        "1",
        "--content",
        "blank",
    )
    assert result.returncode == 0, result.stderr
    doc = pymupdf.open(str(out_pdf))
    for page in doc:
        xref = page.get_images(full=True)[0][0]
        img = np.frombuffer(doc.xref_stream(xref), dtype=np.uint8)
        img = img.reshape(H, W, 3)
        lum = img.mean(axis=2)
        # Inside the (uniform paper) page every pixel is bright; outside is the
        # dark-gray canvas. No dark text ink pixels exist in the page area.
        page_mask = lum > 100
        assert page_mask.sum() > 0.2 * W * H
        assert lum[page_mask].min() >= 235
        in_between = ((lum > 60) & (lum < 235)).sum()
        assert in_between == 0
    doc.close()


def test_same_seed_is_byte_identical_and_different_seed_differs(tmp_path, run_cli):
    args = ("--family", "all", "--pages", "6", "--seed", "42")
    r1, pdf1, truth1 = _run_synth(run_cli, tmp_path, *args, name="a")
    r2, pdf2, truth2 = _run_synth(run_cli, tmp_path, *args, name="b")
    assert r1.returncode == 0 and r2.returncode == 0, (r1.stderr, r2.stderr)
    assert _sha256(pdf1) == _sha256(pdf2)
    assert _sha256(truth1) == _sha256(truth2)

    r3, pdf3, truth3 = _run_synth(
        run_cli, tmp_path, "--family", "all", "--pages", "6", "--seed", "43", name="c"
    )
    assert r3.returncode == 0, r3.stderr
    assert _sha256(pdf3) != _sha256(pdf1)
    assert _sha256(truth3) != _sha256(truth1)


def test_custom_width_height_sets_truth_dims_and_mediabox(tmp_path, run_cli):
    w, h = 320, 400
    out_pdf = tmp_path / "custom.pdf"
    truth_path = tmp_path / "custom.json"
    result = run_cli(
        "synth",
        "--family",
        "homography",
        "--pages",
        "2",
        "--seed",
        "8",
        "--width",
        str(w),
        "--height",
        str(h),
        "-o",
        out_pdf,
        "--truth",
        truth_path,
    )
    assert result.returncode == 0, result.stderr
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    doc = pymupdf.open(str(out_pdf))
    for i, rec in enumerate(truth["pages"]):
        assert rec["width_px"] == w and rec["height_px"] == h
        assert np.allclose(
            rec["media_box_pt"],
            [0.0, 0.0, w * 72.0 / DPI, h * 72.0 / DPI],
            atol=1e-3,
        )
        assert abs(doc[i].mediabox.width - w * 72.0 / DPI) < 1e-3
        assert abs(doc[i].mediabox.height - h * 72.0 / DPI) < 1e-3
        imgs = doc[i].get_images(full=True)
        assert imgs[0][2] == w and imgs[0][3] == h
        src = _decode_png(rec["source_png_base64"])
        assert src.shape == (h, w, 3)
    doc.close()


def test_pdf_embeds_exact_canvas_image(tmp_path):
    out_pdf = tmp_path / "s.pdf"
    truth_path = tmp_path / "t.json"
    specs = SynthGenerator().generate(
        "crease",
        pages=1,
        seed=4,
        out_pdf=out_pdf,
        truth_path=truth_path,
        width=W,
        height=H,
        content="text",
    )
    doc = pymupdf.open(str(out_pdf))
    xref = doc[0].get_images(full=True)[0][0]
    raw = np.frombuffer(doc.xref_stream(xref), dtype=np.uint8).reshape(H, W, 3)
    assert np.array_equal(raw, specs[0].image_rgb)
    doc.close()


def test_invalid_family_or_content_is_rejected(tmp_path, run_cli):
    out_pdf = tmp_path / "bad.pdf"
    truth = tmp_path / "bad.json"
    result = run_cli(
        "synth",
        "--family",
        "bogus",
        "--pages",
        "1",
        "--seed",
        "1",
        "-o",
        out_pdf,
        "--truth",
        truth,
    )
    assert result.returncode != 0
    assert result.stderr.strip() != ""
    result = run_cli(
        "synth",
        "--family",
        "similarity",
        "--pages",
        "1",
        "--seed",
        "1",
        "--content",
        "bogus",
        "-o",
        out_pdf,
        "--truth",
        truth,
    )
    assert result.returncode != 0
    assert result.stderr.strip() != ""


# ---------------------------------------------------------------------------
# Visual sanity: page coverage, margins, contrast, family distinctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", FAMILIES)
def test_rendered_pages_fit_canvas_with_reasonable_coverage(family):
    for seed in range(6):
        specs = SynthPageGenerator().generate(
            family=family, pages=1, seed=seed, width=W, height=H, content="text"
        )
        img = specs[0].image_rgb
        assert img.shape == (H, W, 3) and img.dtype == np.uint8
        lum = img.mean(axis=2)
        # Border is pure dark-gray background (no clipping at canvas edges).
        border = np.concatenate([lum[0], lum[-1], lum[:, 0], lum[:, -1]])
        assert border.max() <= 40, f"{family} seed={seed} touches canvas edge"
        # Corners are background.
        for cy, cx in ((0, 0), (0, W - 1), (H - 1, 0), (H - 1, W - 1)):
            assert lum[cy, cx] <= 40
        bright = lum > 100
        frac = float(bright.mean())
        assert 0.30 < frac < 0.92, f"{family} seed={seed} coverage={frac:.3f}"
        # Bright paper interior: clear contrast against background.
        interior = lum[bright]
        assert np.median(interior) > 200
        # Close over the text glyph holes to get the page footprint, then check
        # that dark ink marks are visible inside it.
        kernel = np.ones((15, 15), dtype=np.uint8)
        page_mask = (
            cv2.morphologyEx(bright.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
        )
        ink = lum[page_mask]
        assert ink.min() < 70, f"{family} seed={seed} has no visible text ink"
        assert (ink < 100).mean() > 0.005, f"{family} seed={seed} text ink too sparse"
        # Background contrast.
        assert abs(float(interior.mean()) - float(border.mean())) > 80


def test_flat_families_are_quadrilaterals_and_curved_are_not():
    """Flat families keep the page boundary straight; curved ones bend it."""

    def boundary_sag(family, seed):
        spec = SynthPageGenerator().generate(
            family=family, pages=1, seed=seed, width=W, height=H, content="blank"
        )[0]
        img = spec.image_rgb.astype(float).mean(axis=2)
        mask = img > 100
        # For each column, top boundary row.
        cols = np.where(mask.any(axis=0))[0]
        top = np.array([np.argmax(mask[:, c]) for c in cols], dtype=float)
        xs = cols.astype(float)
        # Straight-line residual of top boundary over the central 60% of columns.
        lo, hi = int(len(cols) * 0.2), int(len(cols) * 0.8)
        seg_x, seg_y = xs[lo:hi], top[lo:hi]
        p = np.polyfit(seg_x, seg_y, 1)
        return float(np.max(np.abs(seg_y - np.polyval(p, seg_x))))

    for family in ("similarity", "homography"):
        for seed in range(4):
            assert boundary_sag(family, seed) < 1.5
    for family in ("cylinder", "general_developable", "crease", "cone"):
        for seed in range(4):
            assert boundary_sag(family, seed) > 1.5, (family, seed)
