"""Synthetic deformation generator (seam B, T2).

Public API
----------
``SynthPageGenerator().generate(family=..., pages=..., seed=..., width=..., height=..., content=...)``
    In-memory generation of ``PageSpec`` records (flat source, deformed image,
    truth params and deformation field). Reused by later tickets for tests.
``SynthGenerator().generate(...)``
    Generate pages and write the PDF + truth JSON sidecar.
``TruthSidecar.read(path)``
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
    DeformationSampler,
)
from cassiopeia.synth.generator import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    TRUTH_VERSION,
    PagePlan,
    PageSeed,
    PageSpec,
    PngEncoder,
    SynthGenerator,
    SynthPageGenerator,
    SynthPdfWriter,
    TruthSidecar,
)
from cassiopeia.synth.page import FlatPageRenderer, TextLinePainter

__all__ = [
    "BACKGROUND_RGB",
    "CANVAS_DPI",
    "DEFAULT_HEIGHT",
    "DEFAULT_WIDTH",
    "FAMILIES",
    "FIELD_STEP",
    "TRUTH_VERSION",
    "Deformation",
    "DeformationSampler",
    "FlatPageRenderer",
    "PagePlan",
    "PageSeed",
    "PageSpec",
    "PngEncoder",
    "SynthGenerator",
    "SynthPageGenerator",
    "SynthPdfWriter",
    "TextLinePainter",
    "TruthSidecar",
    "deform",
    "page",
]
