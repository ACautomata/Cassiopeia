"""Synthetic deformation generator (seam B, T2).

Public API
----------
``generate_pages(family=..., pages=..., seed=..., width=..., height=..., content=...)``
    In-memory generation of ``PageSpec`` records (flat source, deformed image,
    truth params and deformation field). Reused by later tickets for tests.
``generate_synth(...)``
    Generate pages and write the PDF + truth JSON sidecar.
``read_truth(path)``
    Read a truth JSON sidecar.
``deform``
    Pure geometry module: six families, forward/inverse maps, 3D embeddings,
    rendering and truth fields.
"""

from cassiopeia.synth import deform, page
from cassiopeia.synth.deform import (
    BACKGROUND_RGB,
    CANVAS_DPI,
    FAMILIES,
    FIELD_STEP,
    Deformation,
    make_deformation,
    sample_params,
)
from cassiopeia.synth.generator import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    TRUTH_VERSION,
    PageSpec,
    build_truth,
    generate_pages,
    generate_synth,
    parse_families,
    read_truth,
    resolve_contents,
    write_synth_pdf,
    write_truth,
)

__all__ = [
    "BACKGROUND_RGB",
    "CANVAS_DPI",
    "DEFAULT_HEIGHT",
    "DEFAULT_WIDTH",
    "FAMILIES",
    "FIELD_STEP",
    "TRUTH_VERSION",
    "Deformation",
    "PageSpec",
    "build_truth",
    "deform",
    "generate_pages",
    "generate_synth",
    "make_deformation",
    "page",
    "parse_families",
    "read_truth",
    "resolve_contents",
    "sample_params",
    "write_synth_pdf",
    "write_truth",
]
