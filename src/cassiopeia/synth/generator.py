"""Synthetic PDF + truth JSON generator (T2)."""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

from cassiopeia.pdf_io import PdfPageWriter
from cassiopeia.synth.deform import (
    CANVAS_DPI,
    FAMILIES,
    FIELD_STEP,
    Deformation,
    DeformationSampler,
)
from cassiopeia.synth.page import CONTENTS, FlatPageRenderer

TRUTH_VERSION = 1
DEFAULT_WIDTH = 480
DEFAULT_HEIGHT = 640


@dataclass
class PageSpec:
    """One generated synthetic page: flat source, deformed image and truth."""

    page_index: int
    family: str
    params: dict
    content: str
    width: int
    height: int
    source_rgb: np.ndarray
    image_rgb: np.ndarray
    deformation_field: dict
    media_box_pt: list[float]
    source_png_base64: str

    def to_truth_dict(self) -> dict:
        return {
            "page_index": self.page_index,
            "family": self.family,
            "params": self.params,
            "content": self.content,
            "width_px": self.width,
            "height_px": self.height,
            "media_box_pt": [float(v) for v in self.media_box_pt],
            "source_png_base64": self.source_png_base64,
            "deformation_field": self.deformation_field,
        }


class PagePlan:
    """Expands CLI family/content specs into one family and content kind per page."""

    @classmethod
    def families(cls, spec: str, pages: int) -> list[str]:
        """Expand ``--family`` (single, ``all``, or comma-separated list) to N pages.

        A single family repeats for all pages; ``all`` expands to the six families
        in canonical order; lists (including ``all``) cycle across pages.
        """
        if int(pages) < 1:
            raise ValueError(f"pages must be >= 1, got {pages}")
        if not isinstance(spec, str) or not spec.strip():
            raise ValueError(
                "family must be a non-empty family name, 'all', or a comma-separated list"
            )
        tokens: list[str] = []
        for raw in spec.split(","):
            token = raw.strip()
            if not token:
                continue
            if token == "all":
                tokens.extend(FAMILIES)
            elif token in FAMILIES:
                tokens.append(token)
            else:
                raise ValueError(
                    f"unknown deformation family {token!r}; expected one of "
                    f"{', '.join(FAMILIES)}, 'all', or a comma-separated list"
                )
        if not tokens:
            raise ValueError("family list is empty")
        pages = int(pages)
        if len(tokens) == 1:
            return [tokens[0]] * pages
        return [tokens[i % len(tokens)] for i in range(pages)]

    @classmethod
    def contents(cls, content: str, pages: int) -> list[str]:
        """Expand ``--content`` to one kind per page ('mixed' cycles all kinds)."""
        pages = int(pages)
        if content == "mixed":
            return [CONTENTS[i % len(CONTENTS)] for i in range(pages)]
        if content in CONTENTS:
            return [content] * pages
        raise ValueError(
            f"unknown content kind {content!r}; expected one of "
            f"{', '.join(CONTENTS)}, or 'mixed'"
        )


class PngEncoder:
    """Encodes RGB arrays as base64 PNG strings for the truth sidecar."""

    @classmethod
    def encode_base64(cls, rgb: np.ndarray) -> str:
        buffer = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(rgb), mode="RGB").save(
            buffer, format="PNG", compress_level=6
        )
        return base64.b64encode(buffer.getvalue()).decode("ascii")


class PageSeed:
    """Deterministic per-page, per-stream seed derivation."""

    @classmethod
    def derive(cls, seed: int, page_index: int, stream: int) -> int:
        seq = np.random.SeedSequence(
            [int(seed) & 0xFFFFFFFF, int(page_index), int(stream)]
        )
        return int(seq.generate_state(1, dtype=np.uint32)[0])


class SynthPageGenerator:
    """Generates synthetic pages in memory (flat source, deformed image, truth)."""

    def __init__(self):
        self._page_renderer = FlatPageRenderer()
        self._sampler = DeformationSampler()

    def generate(
        self,
        family="similarity",
        pages=1,
        seed=0,
        width=DEFAULT_WIDTH,
        height=DEFAULT_HEIGHT,
        content="text",
    ) -> list[PageSpec]:
        width = int(width)
        height = int(height)
        pages = int(pages)
        if width <= 0 or height <= 0:
            raise ValueError(f"invalid canvas size {width}x{height}")
        if width < 64 or height < 64:
            raise ValueError(
                f"canvas size {width}x{height} is too small (need >= 64 px)"
            )
        families = PagePlan.families(family, pages)
        kinds = PagePlan.contents(content, pages)
        media_box = [0.0, 0.0, width * 72.0 / CANVAS_DPI, height * 72.0 / CANVAS_DPI]

        specs: list[PageSpec] = []
        for index, (family_name, kind) in enumerate(zip(families, kinds)):
            rng = np.random.default_rng(
                np.random.SeedSequence([int(seed) & 0xFFFFFFFF, index])
            )
            params = self._sampler.sample(family_name, rng, width, height)
            deformation = Deformation(family_name, params, width, height)
            source_rgb = self._page_renderer.render(
                kind, width, height, seed=PageSeed.derive(seed, index, 1)
            )
            image_rgb = deformation.render(source_rgb)
            field = deformation.field(FIELD_STEP)
            specs.append(
                PageSpec(
                    page_index=index,
                    family=family_name,
                    params=params,
                    content=kind,
                    width=width,
                    height=height,
                    source_rgb=source_rgb,
                    image_rgb=image_rgb,
                    deformation_field=field,
                    media_box_pt=list(media_box),
                    source_png_base64=PngEncoder.encode_base64(source_rgb),
                )
            )
        return specs


class SynthPdfWriter:
    """Writes one PDF page per generated spec."""

    def write(self, specs, out_pdf) -> None:
        """Write one page per spec; each page is the full rendered canvas image."""
        doc = pymupdf.open()
        try:
            for spec in specs:
                PdfPageWriter.write_image_page(
                    doc, spec.image_rgb, spec.media_box_pt[2], spec.media_box_pt[3]
                )
            doc.save(str(out_pdf), no_new_id=True, reproducible=True)
        finally:
            doc.close()


class TruthSidecar:
    """Builds, writes and reads the synth truth JSON sidecar."""

    @classmethod
    def build(cls, specs, seed: int) -> dict:
        families_in_order: list[str] = []
        for spec in specs:
            if spec.family not in families_in_order:
                families_in_order.append(spec.family)
        return {
            "version": TRUTH_VERSION,
            "seed": int(seed),
            "families": families_in_order,
            "pages": [spec.to_truth_dict() for spec in specs],
        }

    @classmethod
    def write(cls, specs, seed: int, truth_path) -> None:
        truth = cls.build(specs, seed)
        text = json.dumps(truth, ensure_ascii=False, allow_nan=False, indent=1)
        Path(truth_path).write_text(text + "\n", encoding="utf-8")

    @classmethod
    def read(cls, path) -> dict:
        """Read a synth truth JSON sidecar."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "pages" not in data:
            raise ValueError(f"not a synth truth file: {path}")
        return data


class SynthGenerator:
    """Generates pages, writes the PDF and truth sidecar, returns the PageSpecs."""

    def __init__(self):
        self._page_generator = SynthPageGenerator()
        self._pdf_writer = SynthPdfWriter()

    def generate(
        self,
        family,
        pages,
        seed,
        out_pdf,
        truth_path,
        width=DEFAULT_WIDTH,
        height=DEFAULT_HEIGHT,
        content="text",
    ) -> list[PageSpec]:
        specs = self._page_generator.generate(
            family=family,
            pages=pages,
            seed=seed,
            width=width,
            height=height,
            content=content,
        )
        self._pdf_writer.write(specs, out_pdf)
        TruthSidecar.write(specs, seed, truth_path)
        return specs
