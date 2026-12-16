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
    ConeModelFitter,
    ConeUnrollResult,
    ConeUnroller,
    GeneralModel,
    GeneralModelBuilder,
    GeneralUnrollResult,
    GeneralUnroller,
    ModelEvaluation,
    ModelSelection,
    PageContourSampler,
    SurfaceModelEvaluator,
    SurfaceModelRenderer,
    SurfaceModelSelector,
    SurfaceModelSettings,
    TextLineResidualMeasurer,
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
    "ConeModelFitter",
    "ConeUnrollResult",
    "ConeUnroller",
    "CylinderModel",
    "CylinderModelFitter",
    "CylinderUnroller",
    "FlatRectification",
    "FlatRectifier",
    "GeneralModel",
    "GeneralModelBuilder",
    "GeneralUnrollResult",
    "GeneralUnroller",
    "MODEL_NAMES",
    "ModelEvaluation",
    "ModelSelection",
    "PageBoundaryDetector",
    "PageContourSampler",
    "PageQuad",
    "PageRectangularityMeasurer",
    "PlanarHomography",
    "SurfaceModelEvaluator",
    "SurfaceModelRenderer",
    "SurfaceModelSelector",
    "SurfaceModelSettings",
    "TextLineResidualMeasurer",
    "TruthDeviationEvaluator",
    "UnrollMapping",
    "UnrollResult",
]
