"""Pure geometry for Cassiopeia: page boundary detection, planar rectification
and cylindrical isometric unrolling.

Modules here hold no PDF/CLI/config I/O; they operate on RGB uint8 arrays in
continuous pixel coordinates (pixel ``(c, r)`` covers ``[c, c+1] x [r, r+1]``
with centre ``(c+0.5, r+0.5)``).
"""

from cassiopeia.geom.homography import (
    BoundaryDetection,
    FlatRectification,
    detect_page_boundary,
    homography_from_points,
    measure_page_rectangularity,
    order_quad,
    rectify_flat,
)
from cassiopeia.geom.unroll import (
    BoundaryCurves,
    CylinderModel,
    UnrollMapping,
    UnrollResult,
    compute_truth_deviation,
    extract_boundary_curves,
    fit_cylinder_model,
    provisional_curved_signals,
    unroll_cylinder,
)

__all__ = [
    "BoundaryCurves",
    "BoundaryDetection",
    "CylinderModel",
    "FlatRectification",
    "UnrollMapping",
    "UnrollResult",
    "compute_truth_deviation",
    "detect_page_boundary",
    "extract_boundary_curves",
    "fit_cylinder_model",
    "homography_from_points",
    "measure_page_rectangularity",
    "order_quad",
    "provisional_curved_signals",
    "rectify_flat",
    "unroll_cylinder",
]
