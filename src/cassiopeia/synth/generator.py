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

from cassiopeia.pdf_io import write_image_page
from cassiopeia.synth import deform, page
from cassiopeia.synth.deform import CANVAS_DPI, FAMILIES, FIELD_STEP

TRUTH_VERSION = 1
DEFAULT_WIDTH = 480
DEFAULT_HEIGHT = 640
CONTENTS = page.CONTENTS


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


def parse_families(spec: str, pages: int) -> list[str]:
    """Expand ``--family`` (single, ``all``, or comma-separated list) to N pages.

    A single family repeats for all pages; ``all`` expands to the six families
    in canonical order; lists (including ``all``) cycle across pages.
    """
    if int(pages) < 1:
        raise ValueError(f"pages must be >= 1, got {pages}")
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("family must be a non-empty family name, 'all', or a comma-separated list")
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


def resolve_contents(content: str, pages: int) -> list[str]:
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


def _encode_png_base64(rgb: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb), mode="RGB").save(
        buffer, format="PNG", compress_level=6
    )
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _page_seed(seed: int, page_index: int, stream: int) -> int:
    seq = np.random.SeedSequence([int(seed) & 0xFFFFFFFF, int(page_index), int(stream)])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def generate_pages(
    family="similarity",
    pages=1,
    seed=0,
    width=DEFAULT_WIDTH,
    height=DEFAULT_HEIGHT,
    content="text",
) -> list[PageSpec]:
    """Generate synthetic pages in memory (flat source, deformed image, truth)."""
    width = int(width)
    height = int(height)
    pages = int(pages)
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid canvas size {width}x{height}")
    if width < 64 or height < 64:
        raise ValueError(f"canvas size {width}x{height} is too small (need >= 64 px)")
    families = parse_families(family, pages)
    kinds = resolve_contents(content, pages)
    media_box = [0.0, 0.0, width * 72.0 / CANVAS_DPI, height * 72.0 / CANVAS_DPI]

    specs: list[PageSpec] = []
    for index, (family_name, kind) in enumerate(zip(families, kinds)):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed) & 0xFFFFFFFF, index]))
        params = deform.sample_params(family_name, rng, width, height)
        deformation = deform.make_deformation(family_name, params, width, height)
        source_rgb = page.render_flat_page(
            kind, width, height, seed=_page_seed(seed, index, 1)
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
                source_png_base64=_encode_png_base64(source_rgb),
            )
        )
    return specs


def write_synth_pdf(specs, out_pdf) -> None:
    """Write one page per spec; each page is the full rendered canvas image."""
    doc = pymupdf.open()
    try:
        for spec in specs:
            write_image_page(
                doc, spec.image_rgb, spec.media_box_pt[2], spec.media_box_pt[3]
            )
        doc.save(str(out_pdf), no_new_id=True, reproducible=True)
    finally:
        doc.close()


def build_truth(specs, seed: int) -> dict:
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


def write_truth(specs, seed: int, truth_path) -> None:
    truth = build_truth(specs, seed)
    text = json.dumps(truth, ensure_ascii=False, allow_nan=False, indent=1)
    Path(truth_path).write_text(text + "\n", encoding="utf-8")


def generate_synth(
    family,
    pages,
    seed,
    out_pdf,
    truth_path,
    width=DEFAULT_WIDTH,
    height=DEFAULT_HEIGHT,
    content="text",
) -> list[PageSpec]:
    """Generate pages, write the PDF and truth sidecar, return the PageSpecs."""
    specs = generate_pages(
        family=family,
        pages=pages,
        seed=seed,
        width=width,
        height=height,
        content=content,
    )
    write_synth_pdf(specs, out_pdf)
    write_truth(specs, seed, truth_path)
    return specs


def read_truth(path) -> dict:
    """Read a synth truth JSON sidecar."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "pages" not in data:
        raise ValueError(f"not a synth truth file: {path}")
    return data
