"""Pure geometry for Cassiopeia: page boundary detection, planar rectification
and cylindrical isometric unrolling.

Modules here hold no PDF/CLI/config I/O; they operate on RGB uint8 arrays in
continuous pixel coordinates (pixel ``(c, r)`` covers ``[c, c+1] x [r, r+1]``
with centre ``(c+0.5, r+0.5)``).
"""

from cassiopeia.geom.homography import (
    BoundaryDetection,
    FlatRectification,
    FlatRectifier,
    PageBoundaryDetector,
    PageQuad,
    PageRectangularityMeasurer,
    PlanarHomography,
)
from cassiopeia.geom.models import (
    MODEL_NAMES,
    ConeModel,
    ConeUnrollResult,
    GeneralModel,
    GeneralUnrollResult,
    ModelEvaluation,
    ModelSelection,
    build_general_model,
    choose_surface_model,
    evaluate_surface_models,
    extract_page_contour_points,
    fit_cone_model,
    model_tolerance,
    render_surface_model,
    unroll_cone,
    unroll_general,
)
from cassiopeia.geom.unroll import (
    BoundaryCurveExtractor,
    BoundaryCurves,
    CylinderModel,
    CylinderModelFitter,
    CylinderUnroller,
    TruthDeviationEvaluator,
    UnrollMapping,
    UnrollResult,
)

__all__ = [
    "BoundaryCurveExtractor",
    "BoundaryCurves",
    "BoundaryDetection",
    "ConeModel",
    "ConeUnrollResult",
    "CylinderModel",
    "CylinderModelFitter",
    "CylinderUnroller",
    "FlatRectification",
    "FlatRectifier",
    "GeneralModel",
    "GeneralUnrollResult",
    "MODEL_NAMES",
    "ModelEvaluation",
    "ModelSelection",
    "PageBoundaryDetector",
    "PageQuad",
    "PageRectangularityMeasurer",
    "PlanarHomography",
    "TruthDeviationEvaluator",
    "UnrollMapping",
    "UnrollResult",
    "build_general_model",
    "choose_surface_model",
    "evaluate_surface_models",
    "extract_page_contour_points",
    "fit_cone_model",
    "model_tolerance",
    "render_surface_model",
    "unroll_cone",
    "unroll_general",
]
