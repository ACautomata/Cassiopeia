from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from pdf_helpers import (
    add_jpeg_raster_page,
    add_raster_page,
    add_vector_page,
    assert_rect_approx,
    pattern_image,
    read_log,
    render_at_image_resolution,
    render_page,
    save_pdf,
)


def test_three_page_raster_pdf_preserves_pages_pixels_mediabox_and_log(tmp_path, run_cli):
    images = [
        pattern_image(300, 400, seed=1),
        pattern_image(320, 400, seed=2),
        pattern_image(280, 380, seed=3),
    ]
    in_pdf = tmp_path / "in.pdf"
    save_pdf(in_pdf, lambda doc: [add_raster_page(doc, img) for img in images])
    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "pages.jsonl"
    config = _no_photometric_config(tmp_path)

    result = run_cli("rectify", in_pdf, "-o", out_pdf, "--log", log, "--config", config)

    assert result.returncode == 0, result.stderr
    assert out_pdf.exists()
    assert log.exists()

    in_doc = pymupdf.open(str(in_pdf))
    out_doc = pymupdf.open(str(out_pdf))
    assert len(out_doc) == 3 == len(in_doc)
    for i, img in enumerate(images):
        # Page MediaBox copied from input.
        assert_rect_approx(out_doc[i].mediabox, in_doc[i].mediabox)
        # Pixel-exact roundtrip in input order.
        rendered = render_at_image_resolution(out_doc, i, img)
        assert rendered.shape == img.shape
        assert np.array_equal(rendered, img), f"page {i} pixels differ"
        # Output image is Flate-compressed and smaller than the raw pixels.
        imgs = out_doc[i].get_images(full=True)
        assert len(imgs) == 1
        xref = imgs[0][0]
        assert imgs[0][2] == img.shape[1] and imgs[0][3] == img.shape[0]
        assert out_doc.xref_get_key(xref, "Filter")[1] == "/FlateDecode"
        assert len(out_doc.xref_stream_raw(xref)) < img.size
        # Decoded image stream equals the input image samples exactly.
        raw = np.frombuffer(out_doc.xref_stream(xref), dtype=np.uint8)
        assert np.array_equal(raw.reshape(img.shape), img)
    assert b"/FlateDecode" in out_pdf.read_bytes()

    records = read_log(log)
    assert len(records) == 3
    for i, rec in enumerate(records):
        assert rec["page_index"] == i
        # Full-bleed pattern raster has no page border -> T3 boundary_not_found
        # passthrough. With T7 the page has insufficient text cues, so it is
        # classified unclassified (low_confidence + unfold_skipped).
        assert rec["flags"] == [
            "boundary_not_found",
            "low_confidence",
            "unfold_skipped",
        ]
        assert isinstance(rec["processing_time_ms"], (int, float))
        assert rec["processing_time_ms"] >= 0
        assert rec["error"] is None



def _no_photometric_config(tmp_path):
    """Config isolating T1's pixel-exact extraction/writing contract.

    With T9 integrated, default rectify photometrically processes raster
    pages (binarization/G4/MRC for monochrome, background flattening for
    color), so pixel-exact roundtrip tests disable the photometric stage via
    `[photometric] enabled = false`. T1 still tests its own layer here.
    """
    cfg = tmp_path / "no_photometric.toml"
    cfg.write_text("[photometric]\nenabled = false\n", encoding="utf-8")
    return cfg


@pytest.mark.parametrize(
    "page_size_arg,expected_mm",
    [
        ("185x260", (185.0, 260.0)),
        ("148.5x210mm", (148.5, 210.0)),
    ],
)
def test_page_size_overrides_output_mediabox(tmp_path, run_cli, page_size_arg, expected_mm):
    images = [pattern_image(300, 400, seed=4), pattern_image(200, 300, seed=5)]
    in_pdf = tmp_path / "in.pdf"
    save_pdf(in_pdf, lambda doc: [add_raster_page(doc, img) for img in images])
    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "pages.jsonl"

    result = run_cli(
        "rectify", in_pdf, "-o", out_pdf, "--log", log, "--page-size", page_size_arg
    )

    assert result.returncode == 0, result.stderr
    out_doc = pymupdf.open(str(out_pdf))
    assert len(out_doc) == 2
    expected_w = expected_mm[0] * 72.0 / 25.4
    expected_h = expected_mm[1] * 72.0 / 25.4
    for page in out_doc:
        assert abs(page.mediabox.width - expected_w) < 1e-3
        assert abs(page.mediabox.height - expected_h) < 1e-3
        assert len(page.get_images(full=True)) == 1



def test_vector_page_passes_through_with_vector_flag(tmp_path, run_cli):
    in_pdf = tmp_path / "in.pdf"
    save_pdf(in_pdf, lambda doc: add_vector_page(doc, text="vector page marker"))
    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "pages.jsonl"

    result = run_cli("rectify", in_pdf, "-o", out_pdf, "--log", log)

    assert result.returncode == 0, result.stderr
    in_doc = pymupdf.open(str(in_pdf))
    out_doc = pymupdf.open(str(out_pdf))
    assert len(out_doc) == 1
    assert_rect_approx(out_doc[0].mediabox, in_doc[0].mediabox)
    # The page is passed through unchanged: no rasterized replacement, text kept.
    assert out_doc[0].get_images(full=True) == []
    assert "vector page marker" in out_doc[0].get_text()
    assert np.array_equal(render_page(out_doc, 0, 1.5), render_page(in_doc, 0, 1.5))

    records = read_log(log)
    assert len(records) == 1
    assert records[0]["page_index"] == 0
    assert records[0]["flags"] == ["vector"]
    assert records[0]["error"] is None


def test_raster_page_with_text_layer_drops_text_and_flags(tmp_path, run_cli):
    img = pattern_image(300, 400, seed=6)
    in_pdf = tmp_path / "in.pdf"
    save_pdf(
        in_pdf,
        lambda doc: add_raster_page(doc, img, text="overlay text layer"),
    )
    in_doc = pymupdf.open(str(in_pdf))
    assert "overlay text layer" in in_doc[0].get_text()

    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "pages.jsonl"
    config = _no_photometric_config(tmp_path)
    result = run_cli("rectify", in_pdf, "-o", out_pdf, "--log", log, "--config", config)

    assert result.returncode == 0, result.stderr
    out_doc = pymupdf.open(str(out_pdf))
    assert out_doc[0].get_text().strip() == ""
    rendered = render_at_image_resolution(out_doc, 0, img)
    assert np.array_equal(rendered, img)
    records = read_log(log)
    assert len(records) == 1
    assert records[0]["flags"] == [
        "text_layer_dropped",
        "boundary_not_found",
        "low_confidence",
        "unfold_skipped",
    ]


def test_corrupt_page_passes_through_with_error_and_other_pages_normal(tmp_path, run_cli):
    good0 = pattern_image(300, 400, seed=7)
    good2 = pattern_image(260, 360, seed=8)

    def build(doc):
        add_raster_page(doc, good0)
        page = add_raster_page(
            doc, pattern_image(200, 200, seed=9), corrupt=True, text="corrupt page marker"
        )
        page.draw_rect(pymupdf.Rect(5, 40, 80, 90), color=(1, 0, 0), fill=(1, 0.9, 0.9))
        add_raster_page(doc, good2)

    in_pdf = tmp_path / "in.pdf"
    save_pdf(in_pdf, build)
    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "pages.jsonl"
    config = _no_photometric_config(tmp_path)
    result = run_cli("rectify", in_pdf, "-o", out_pdf, "--log", log, "--config", config)

    assert result.returncode == 0, result.stderr
    out_doc = pymupdf.open(str(out_pdf))
    assert len(out_doc) == 3
    for index, img in [(0, good0), (2, good2)]:
        rendered = render_at_image_resolution(out_doc, index, img)
        assert np.array_equal(rendered, img), f"page {index} should be normal"

    # Corrupt page is passed through untouched: vector/text content and image kept.
    assert "corrupt page marker" in out_doc[1].get_text()
    assert len(out_doc[1].get_drawings()) >= 1
    assert len(out_doc[1].get_images(full=True)) == 1

    records = read_log(log)
    assert len(records) == 3
    assert [rec["page_index"] for rec in records] == [0, 1, 2]
    # T7: featureless pattern pages have insufficient cues -> unclassified.
    no_cues = ["boundary_not_found", "low_confidence", "unfold_skipped"]
    assert records[0]["flags"] == no_cues and records[0]["error"] is None
    assert records[2]["flags"] == no_cues and records[2]["error"] is None
    assert records[1]["flags"] == ["corrupted"]
    assert isinstance(records[1]["error"], str) and records[1]["error"]


def test_low_resolution_page_flagged_by_default_threshold(tmp_path, run_cli):
    normal = pattern_image(300, 400, seed=10)  # 300 px / (144 pt / 72) = 150 dpi
    low_res = pattern_image(100, 150, seed=11)  # 100 px / (144 pt / 72) = 50 dpi
    in_pdf = tmp_path / "in.pdf"
    save_pdf(
        in_pdf,
        lambda doc: [
            add_raster_page(doc, normal),
            add_raster_page(doc, low_res, page_size_pt=(144.0, 216.0)),
        ],
    )
    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "pages.jsonl"
    config = _no_photometric_config(tmp_path)

    result = run_cli("rectify", in_pdf, "-o", out_pdf, "--log", log, "--config", config)

    assert result.returncode == 0, result.stderr
    records = read_log(log)
    assert len(records) == 2
    assert records[0]["flags"] == [
        "boundary_not_found",
        "low_confidence",
        "unfold_skipped",
    ]
    assert records[1]["flags"] == [
        "low_resolution",
        "boundary_not_found",
        "low_confidence",
        "unfold_skipped",
    ]
    # Flagged page still produces pixel-exact output.
    out_doc = pymupdf.open(str(out_pdf))
    for index, img in [(0, normal), (1, low_res)]:
        assert np.array_equal(render_at_image_resolution(out_doc, index, img), img)


@pytest.mark.parametrize(
    "min_dpi,expect_low",
    [
        (40.0, False),
        (200.0, True),
    ],
)
def test_config_toml_merges_over_defaults_for_min_dpi(
    tmp_path, run_cli, min_dpi, expect_low
):
    img = pattern_image(300, 400, seed=12)  # 150 dpi at default page size
    in_pdf = tmp_path / "in.pdf"
    save_pdf(in_pdf, lambda doc: add_raster_page(doc, img))
    config = tmp_path / "calib.toml"
    config.write_text(
        f"[pdf]\nmin_dpi = {min_dpi}\n\n[future_section]\nunknown_key = 1\n",
        encoding="utf-8",
    )
    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "pages.jsonl"

    result = run_cli("rectify", in_pdf, "-o", out_pdf, "--log", log, "--config", config)

    assert result.returncode == 0, result.stderr
    flags = read_log(log)[0]["flags"]
    assert ("low_resolution" in flags) is expect_low


def test_repo_default_toml_matches_no_config_defaults(tmp_path, run_cli):
    low_res = pattern_image(100, 150, seed=13)
    in_pdf = tmp_path / "in.pdf"
    save_pdf(
        in_pdf,
        lambda doc: add_raster_page(doc, low_res, page_size_pt=(144.0, 216.0)),
    )
    default_toml = Path(__file__).resolve().parents[1] / "config" / "default.toml"
    assert default_toml.exists()

    log_default = tmp_path / "default.jsonl"
    out_default = tmp_path / "default.pdf"
    result = run_cli("rectify", in_pdf, "-o", out_default, "--log", log_default)
    assert result.returncode == 0, result.stderr

    log_toml = tmp_path / "toml.jsonl"
    out_toml = tmp_path / "toml.pdf"
    result = run_cli(
        "rectify", in_pdf, "-o", out_toml, "--log", log_toml, "--config", default_toml
    )
    assert result.returncode == 0, result.stderr

    assert read_log(log_default)[0]["flags"] == [
        "low_resolution",
        "boundary_not_found",
        "low_confidence",
        "unfold_skipped",
    ]
    assert read_log(log_toml)[0]["flags"] == read_log(log_default)[0]["flags"]


def test_mixed_document_logs_one_line_per_page_in_input_order(tmp_path, run_cli):
    high0 = pattern_image(300, 400, seed=20)
    low_text = pattern_image(100, 150, seed=21)
    high_text = pattern_image(300, 400, seed=22)

    def build(doc):
        add_raster_page(doc, high0)
        add_vector_page(doc, text="vector page")
        add_raster_page(doc, low_text, page_size_pt=(144.0, 216.0), text="text layer")
        add_raster_page(doc, pattern_image(200, 200, seed=23), corrupt=True, text="corrupt")
        add_raster_page(doc, high_text, text="another text layer")

    in_pdf = tmp_path / "mixed.pdf"
    save_pdf(in_pdf, build)
    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "pages.jsonl"
    config = _no_photometric_config(tmp_path)

    result = run_cli("rectify", in_pdf, "-o", out_pdf, "--log", log, "--config", config)

    assert result.returncode == 0, result.stderr
    in_doc = pymupdf.open(str(in_pdf))
    out_doc = pymupdf.open(str(out_pdf))
    assert len(out_doc) == len(in_doc) == 5
    for i in range(5):
        assert_rect_approx(out_doc[i].mediabox, in_doc[i].mediabox)

    # Output pixels follow input page order for raster pages, text dropped for page 2 and 4.
    for index, img in [(0, high0), (2, low_text), (4, high_text)]:
        assert np.array_equal(render_at_image_resolution(out_doc, index, img), img)
        assert out_doc[index].get_text().strip() == ""
    # Vector page kept its text; corrupt page passed through untouched.
    assert "vector page" in out_doc[1].get_text()
    assert "corrupt" in out_doc[3].get_text()

    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
    records = read_log(log)
    assert [rec["page_index"] for rec in records] == list(range(5))
    unclassified_no_boundary = {"boundary_not_found", "low_confidence", "unfold_skipped"}
    expected_flags = [
        unclassified_no_boundary,
        {"vector"},
        {"text_layer_dropped", "low_resolution"} | unclassified_no_boundary,
        {"corrupted"},
        {"text_layer_dropped"} | unclassified_no_boundary,
    ]
    for rec, expected in zip(records, expected_flags):
        assert isinstance(rec["flags"], list)
        assert set(rec["flags"]) == expected
        assert isinstance(rec["processing_time_ms"], (int, float))
        assert rec["processing_time_ms"] >= 0
        assert isinstance(rec.get("error"), (str, type(None)))
    assert records[3]["error"]
    for index in (0, 1, 2, 4):
        assert records[index]["error"] is None


def test_synth_subcommand_is_wired(tmp_path, run_cli):
    # T1 originally checked that `synth` was a clear "not implemented" stub;
    # T2 replaces the stub with the real generator.
    out_pdf = tmp_path / "synth.pdf"
    truth = tmp_path / "truth.json"
    result = run_cli(
        "synth",
        "--family",
        "all",
        "--pages",
        "1",
        "--seed",
        "1",
        "-o",
        out_pdf,
        "--truth",
        truth,
    )
    assert result.returncode == 0, result.stderr
    assert out_pdf.is_file()
    assert truth.is_file()


def test_invalid_page_size_is_rejected(tmp_path, run_cli):
    in_pdf = tmp_path / "in.pdf"
    save_pdf(in_pdf, lambda doc: add_raster_page(doc, pattern_image(60, 80, seed=24)))
    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "pages.jsonl"
    result = run_cli(
        "rectify", in_pdf, "-o", out_pdf, "--log", log, "--page-size", "185xbogus"
    )
    assert result.returncode != 0
    assert not out_pdf.exists()
    assert "page" in result.stderr.lower()


def test_missing_input_pdf_fails_cleanly(tmp_path, run_cli):
    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "pages.jsonl"
    result = run_cli(
        "rectify", tmp_path / "missing.pdf", "-o", out_pdf, "--log", log
    )
    assert result.returncode != 0
    assert "missing.pdf" in result.stderr
    assert "Traceback" not in result.stderr


def test_jpeg_encoded_embedded_raster_is_extracted_and_written_as_flate(
    tmp_path, run_cli
):
    img = pattern_image(300, 400, seed=30)
    ok, encoded = cv2.imencode(".jpg", img[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    expected = cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1].copy()

    in_pdf = tmp_path / "in.pdf"
    save_pdf(in_pdf, lambda doc: add_jpeg_raster_page(doc, img))
    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "pages.jsonl"
    config = _no_photometric_config(tmp_path)

    result = run_cli("rectify", in_pdf, "-o", out_pdf, "--log", log, "--config", config)

    assert result.returncode == 0, result.stderr
    out_doc = pymupdf.open(str(out_pdf))
    rendered = render_at_image_resolution(out_doc, 0, expected)
    assert np.array_equal(rendered, expected)
    imgs = out_doc[0].get_images(full=True)
    assert len(imgs) == 1
    assert out_doc.xref_get_key(imgs[0][0], "Filter")[1] == "/FlateDecode"
    assert read_log(log)[0]["flags"] == [
        "boundary_not_found",
        "low_confidence",
        "unfold_skipped",
    ]
