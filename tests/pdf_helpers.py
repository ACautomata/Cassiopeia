"""Helpers for building small test PDFs and inspecting PDFs in CLI tests."""

import json
import zlib
from pathlib import Path

import numpy as np
import pymupdf


def pattern_image(width, height, seed=0, block=8):
    """A smooth-ish, compressible RGB image with distinct content per seed."""
    rng = np.random.default_rng(seed)
    small = rng.integers(
        0, 256, size=(height // block + 1, width // block + 1, 3), dtype=np.uint8
    )
    img = np.repeat(np.repeat(small, block, axis=0), block, axis=1)[:height, :width]
    return np.ascontiguousarray(img)


def add_raster_page(doc, rgb, *, dpi=150.0, page_size_pt=None, text=None, corrupt=False):
    """Append a page showing `rgb` as a manually embedded FlateDecode Image XObject.

    The image fills the whole page. With `corrupt=True` the image stream holds
    garbage instead of a valid zlib stream.
    """
    height, width = rgb.shape[:2]
    if page_size_pt is None:
        page_size_pt = (width * 72.0 / dpi, height * 72.0 / dpi)
    page = doc.new_page(width=page_size_pt[0], height=page_size_pt[1])
    xref = doc.get_new_xref()
    doc.update_object(
        xref,
        f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
        "/ColorSpace /DeviceRGB /BitsPerComponent 8 >>",
    )
    data = (
        b"this is not a valid zlib stream " * 16
        if corrupt
        else zlib.compress(rgb.tobytes())
    )
    doc.update_stream(xref, data, compress=False)
    doc.xref_set_key(xref, "Filter", "/FlateDecode")
    page.insert_image(page.rect, xref=xref, keep_proportion=False)
    if text:
        page.insert_text((8, 20), text, fontsize=10)
    return page


def add_vector_page(doc, width_pt=200.0, height_pt=260.0, text="vector page"):
    """Append a page containing only vector drawings and text (no raster)."""
    page = doc.new_page(width=width_pt, height=height_pt)
    page.draw_rect(
        pymupdf.Rect(10, 10, width_pt - 10, height_pt - 10),
        color=(0, 0, 0),
        fill=(0.85, 0.85, 0.85),
    )
    page.draw_line(
        (10, 10), (width_pt - 10, height_pt - 10), color=(0.2, 0.2, 0.8), width=2
    )
    page.insert_text((20, 40), text, fontsize=14)
    return page


def save_pdf(path, build):
    doc = pymupdf.open()
    build(doc)
    doc.save(str(path))
    doc.close()
    return path


def render_page(doc, index, zoom_x, zoom_y=None):
    if zoom_y is None:
        zoom_y = zoom_x
    pix = doc[index].get_pixmap(
        matrix=pymupdf.Matrix(zoom_x, zoom_y), alpha=False
    )
    arr = np.frombuffer(pix.samples, dtype=np.uint8)
    return arr.reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()


def render_at_image_resolution(doc, index, rgb):
    """Render a page so that its raster covers exactly the image's pixel grid."""
    height, width = rgb.shape[:2]
    rect = doc[index].rect
    return render_page(doc, index, width / rect.width, height / rect.height)


def read_log(path):
    path = Path(path)
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def assert_rect_approx(actual, expected, tol=1e-6):
    assert abs(actual.width - expected.width) < tol
    assert abs(actual.height - expected.height) < tol
    assert abs(actual.x0 - expected.x0) < tol
    assert abs(actual.y0 - expected.y0) < tol


def add_jpeg_raster_page(doc, rgb, *, dpi=150.0, quality=92):
    """Append a page whose embedded raster is a JPEG (/DCTDecode) Image XObject."""
    import cv2

    height, width = rgb.shape[:2]
    ok, encoded = cv2.imencode(
        ".jpg", rgb[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    assert ok
    jpeg_bytes = encoded.tobytes()
    page = doc.new_page(width=width * 72.0 / dpi, height=height * 72.0 / dpi)
    xref = doc.get_new_xref()
    doc.update_object(
        xref,
        f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
        "/ColorSpace /DeviceRGB /BitsPerComponent 8 >>",
    )
    doc.update_stream(xref, jpeg_bytes, compress=False)
    doc.xref_set_key(xref, "Filter", "/DCTDecode")
    page.insert_image(page.rect, xref=xref, keep_proportion=False)
    assert doc.xref_get_key(xref, "Filter")[1] == "/DCTDecode"
    return page


def decode_jpeg_rgb(jpeg_bytes):
    """Reference decode of JPEG bytes to RGB (what the embedded raster contains)."""
    import cv2

    arr = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    return arr[:, :, ::-1].copy()
