"""Pure geometry for Cassiopeia.

Modules here hold no PDF/CLI/config I/O; they operate on RGB uint8 arrays in
continuous pixel coordinates (pixel ``(c, r)`` covers ``[c, c+1] x [r, r+1]``
with centre ``(c+0.5, r+0.5)``).
"""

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
    "CylinderModel",
    "UnrollMapping",
    "UnrollResult",
    "compute_truth_deviation",
    "extract_boundary_curves",
    "fit_cylinder_model",
    "provisional_curved_signals",
    "unroll_cylinder",
]
