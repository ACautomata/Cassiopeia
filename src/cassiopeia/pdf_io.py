"""PDF input extraction and output writing (PyMuPDF adapter)."""

from __future__ import annotations

import io
import re
import zlib
from dataclasses import dataclass

import cv2
import numpy as np
import pymupdf
from PIL import Image

_PAGE_SIZE_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*[xX]\s*(\d+(?:\.\d+)?)\s*(mm)?\s*$",
    re.IGNORECASE,
)


class ImageDecodeError(Exception):
    """Raised when an embedded page image is unusable (corrupt or zero size)."""


@dataclass
class RasterImage:
    width: int
    height: int
    rgb: np.ndarray  # (height, width, 3) uint8, RGB order


class PageSizeSpec:
    """Parses `WxH` millimetre page-size specs into PDF points."""

    @classmethod
    def parse(cls, value: str) -> tuple[float, float]:
        """Parse `WxH` (millimetres, optional `mm` suffix) into PDF points."""
        match = _PAGE_SIZE_RE.match(value)
        if not match:
            raise ValueError(
                f"invalid page size {value!r}; expected WxH in mm, e.g. 185x260 or 185x260mm"
            )
        width_mm = float(match.group(1))
        height_mm = float(match.group(2))
        if width_mm <= 0 or height_mm <= 0:
            raise ValueError(f"page size must be positive, got {value!r}")
        return (width_mm * 72.0 / 25.4, height_mm * 72.0 / 25.4)


class PageRasterExtractor:
    """Extracts the embedded raster covering a PDF page."""

    @classmethod
    def extract(cls, doc, page, pdf_config) -> RasterImage | None:
        """Extract the embedded raster covering `page`, or None if the page is vector.

        Raises ImageDecodeError if a covering raster exists but cannot be decoded.
        """
        infos = page.get_image_info(xrefs=True)
        page_rect = page.rect
        page_area = page_rect.width * page_rect.height
        min_coverage = float(pdf_config.get("min_page_coverage", 0.5))

        candidates = []
        for info in infos:
            xref = info.get("xref", 0)
            if not xref or page_area <= 0:
                continue
            bbox = pymupdf.Rect(info["bbox"]) & page_rect
            coverage = (bbox.width * bbox.height) / page_area
            if coverage < min_coverage:
                continue
            width = int(info.get("width", 0))
            height = int(info.get("height", 0))
            candidates.append((width * height, xref, info))

        if not candidates:
            return None

        _, xref, info = max(candidates, key=lambda item: item[0])
        if int(info.get("width", 0)) <= 0 or int(info.get("height", 0)) <= 0:
            raise ImageDecodeError("image has zero size")
        return cls._decode_image(doc, xref, info)

    @classmethod
    def _decode_image(cls, doc, xref, info) -> RasterImage:
        width = int(info["width"])
        height = int(info["height"])
        cs_name = info.get("cs-name") or ""
        bpc = int(info.get("bpc", 0))
        filter_type, filter_value = doc.xref_get_key(xref, "Filter")

        if (
            bpc == 8
            and cs_name in ("DeviceRGB", "DeviceGray")
            and (filter_value in ("/FlateDecode", "null") or filter_type == "null")
        ):
            try:
                raw = doc.xref_stream(xref)
            except Exception as exc:  # pragma: no cover - defensive
                raise ImageDecodeError(f"cannot decode image stream: {exc}") from exc
            components = 3 if cs_name == "DeviceRGB" else 1
            expected = width * height * components
            if len(raw) < expected:
                raise ImageDecodeError(
                    f"image stream truncated: got {len(raw)} bytes, expected {expected}"
                )
            samples = np.frombuffer(raw[:expected], dtype=np.uint8).reshape(
                height, width, components
            )
            rgb = (
                np.ascontiguousarray(np.repeat(samples, 3, axis=2))
                if components == 1
                else np.ascontiguousarray(samples)
            )
            return RasterImage(width=width, height=height, rgb=rgb)

        # Other encodings (JPEG/DCT, PNG-predictor, 1-bit, indexed, ...): let PyMuPDF
        # normalise the embedded image to a standalone image file, then decode it.
        return cls._decode_via_cv2(doc, xref, width, height)

    @classmethod
    def _decode_via_cv2(cls, doc, xref, width, height) -> RasterImage:
        try:
            extracted = doc.extract_image(xref)
        except Exception as exc:
            raise ImageDecodeError(f"cannot extract image: {exc}") from exc
        data = extracted.get("image") if isinstance(extracted, dict) else None
        if not data:
            raise ImageDecodeError("image extraction returned no data")

        arr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is None or arr.size == 0:
            raise ImageDecodeError("image bytes could not be decoded")

        if arr.ndim == 2:
            rgb = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.shape[2] == 2:
            rgb = np.repeat(arr[:, :, 0:1], 3, axis=2)
        elif arr.shape[2] == 4:
            rgb = arr[:, :, 2::-1]  # BGRA -> RGB
        elif arr.shape[2] == 3:
            rgb = arr[:, :, ::-1]  # BGR -> RGB
        else:
            raise ImageDecodeError(f"unsupported decoded channel count {arr.shape[2]}")

        decoded_height, decoded_width = rgb.shape[:2]
        if decoded_width <= 0 or decoded_height <= 0:
            raise ImageDecodeError("decoded image has zero size")
        if (decoded_width, decoded_height) != (width, height):
            raise ImageDecodeError(
                f"decoded image is {decoded_width}x{decoded_height}, declared {width}x{height}"
            )
        return RasterImage(
            width=decoded_width,
            height=decoded_height,
            rgb=np.ascontiguousarray(rgb),
        )


class ImageXObjectWriter:
    """Creates manual PDF Image XObjects with explicit Filter keys."""

    @classmethod
    def create(
        cls,
        doc,
        width: int,
        height: int,
        data: bytes,
        filter_name: str,
        *,
        colorspace: str | None = "/DeviceRGB",
        bits_per_component: int = 8,
        decode_parms: str | None = None,
        image_mask: bool = False,
    ):
        """Create a manual Image XObject with an explicit Filter key.

        `update_stream(compress=False)` is used everywhere so the caller controls
        the exact compressed bytes and Filter (Flate zlib data, G4 strip, JPEG).
        """
        xref = doc.get_new_xref()
        doc.update_object(xref, "<< /Type /XObject /Subtype /Image >>")
        doc.update_stream(xref, data, compress=False)
        doc.xref_set_key(xref, "Subtype", "/Image")
        doc.xref_set_key(xref, "Width", str(int(width)))
        doc.xref_set_key(xref, "Height", str(int(height)))
        if image_mask:
            doc.xref_set_key(xref, "ImageMask", "true")
            doc.xref_set_key(xref, "BitsPerComponent", "1")
        else:
            doc.xref_set_key(xref, "ColorSpace", colorspace)
            doc.xref_set_key(xref, "BitsPerComponent", str(int(bits_per_component)))
        doc.xref_set_key(xref, "Filter", filter_name)
        if decode_parms is not None:
            doc.xref_set_key(xref, "DecodeParms", decode_parms)
        return xref

    @classmethod
    def g4_strip_bytes(cls, bits: np.ndarray) -> bytes:
        """Encode a binary image (0 = ink/black, 255 = paper/white) as CCITT G4.

        Pillow writes a Group4 TIFF; the strip bytes are extracted via IFD tags
        273 (StripOffsets) and 279 (StripByteCounts).
        """
        bits = np.ascontiguousarray(bits, dtype=np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(bits, mode="L").convert("1", dither=Image.Dither.NONE).save(
            buffer, format="TIFF", compression="group4"
        )
        tiff = buffer.getvalue()
        image = Image.open(io.BytesIO(tiff))
        offsets = image.tag_v2[273]
        counts = image.tag_v2[279]
        if not isinstance(offsets, (tuple, list)):
            offsets = (offsets,)
        if not isinstance(counts, (tuple, list)):
            counts = (counts,)
        return b"".join(tiff[o : o + c] for o, c in zip(offsets, counts))

    @classmethod
    def g4_decode_parms(cls, width: int, height: int) -> str:
        return (
            f"<< /K -1 /Columns {int(width)} /Rows {int(height)} /BlackIs1 true >>"
        )


class PdfPageWriter:
    """Appends raster, passthrough and photometric pages to a PDF document."""

    @classmethod
    def write_image_page(cls, doc, rgb: np.ndarray, width_pt: float, height_pt: float):
        """Append a page of the given size showing `rgb` as a Flate Image XObject."""
        height, width = rgb.shape[:2]
        page = doc.new_page(width=width_pt, height=height_pt)
        xref = ImageXObjectWriter.create(
            doc,
            width,
            height,
            zlib.compress(rgb.tobytes()),
            "/FlateDecode",
            colorspace="/DeviceRGB",
            bits_per_component=8,
        )
        page.insert_image(page.rect, xref=xref, keep_proportion=False)
        return page

    @classmethod
    def passthrough_page(cls, out_doc, in_doc, page_index, page_size=None):
        """Copy an input page verbatim into the output document (no rasterization)."""
        out_doc.insert_pdf(in_doc, from_page=page_index, to_page=page_index)
        if page_size is not None:
            out_page = out_doc[len(out_doc) - 1]
            out_page.set_mediabox(pymupdf.Rect(0.0, 0.0, page_size[0], page_size[1]))
        return out_doc[len(out_doc) - 1]

    @classmethod
    def write_g4_image_page(cls, doc, bits: np.ndarray, width_pt: float, height_pt: float):
        """Append a page showing a 1-bit CCITT G4 image (0=ink black, 255=white)."""
        height, width = bits.shape[:2]
        page = doc.new_page(width=width_pt, height=height_pt)
        xref = ImageXObjectWriter.create(
            doc,
            width,
            height,
            ImageXObjectWriter.g4_strip_bytes(bits),
            "/CCITTFaxDecode",
            colorspace="/DeviceGray",
            bits_per_component=1,
            decode_parms=ImageXObjectWriter.g4_decode_parms(width, height),
        )
        page.insert_image(page.rect, xref=xref, keep_proportion=False)
        return page

    @classmethod
    def write_jpeg_image_page(
        cls, doc, jpeg_bytes: bytes, width: int, height: int, width_pt: float, height_pt: float
    ):
        """Append a page showing pre-encoded JPEG bytes as a DCT Image XObject."""
        page = doc.new_page(width=width_pt, height=height_pt)
        xref = ImageXObjectWriter.create(
            doc,
            width,
            height,
            jpeg_bytes,
            "/DCTDecode",
            colorspace="/DeviceRGB",
            bits_per_component=8,
        )
        page.insert_image(page.rect, xref=xref, keep_proportion=False)
        return page

    @classmethod
    def write_mrc_page(
        cls,
        doc,
        base_gray: np.ndarray,
        stencil_bits: np.ndarray,
        width_pt: float,
        height_pt: float,
    ):
        """Append an MRC page: Flate grayscale base + G4 1-bit foreground stencil.

        `stencil_bits` uses 0 = black ink (painted over the base via an ImageMask)
        and 255 = transparent.
        """
        height, width = base_gray.shape[:2]
        page = doc.new_page(width=width_pt, height=height_pt)
        base_xref = ImageXObjectWriter.create(
            doc,
            width,
            height,
            zlib.compress(np.ascontiguousarray(base_gray, dtype=np.uint8).tobytes()),
            "/FlateDecode",
            colorspace="/DeviceGray",
            bits_per_component=8,
        )
        page.insert_image(page.rect, xref=base_xref, keep_proportion=False)
        mask_xref = ImageXObjectWriter.create(
            doc,
            width,
            height,
            ImageXObjectWriter.g4_strip_bytes(stencil_bits),
            "/CCITTFaxDecode",
            decode_parms=ImageXObjectWriter.g4_decode_parms(width, height),
            image_mask=True,
        )
        page.insert_image(page.rect, xref=mask_xref, keep_proportion=False)
        return page

    @classmethod
    def write_photometric_page(cls, doc, result, width_pt: float, height_pt: float):
        """Write a `photo.PhotometricResult` as an output PDF page."""
        if result.mode == "color":
            height, width = result.rgb.shape[:2]
            if result.jpeg_bytes is not None:
                return cls.write_jpeg_image_page(
                    doc, result.jpeg_bytes, width, height, width_pt, height_pt
                )
            return cls.write_image_page(doc, result.rgb, width_pt, height_pt)
        if result.mode == "g4":
            return cls.write_g4_image_page(doc, result.bits, width_pt, height_pt)
        if result.mode == "mrc":
            return cls.write_mrc_page(doc, result.gray, result.bits, width_pt, height_pt)
        raise ValueError(f"unknown photometric output mode {result.mode!r}")
