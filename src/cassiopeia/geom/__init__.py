"""Pure geometry for Cassiopeia: page boundary detection and planar rectification.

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

__all__ = [
    "BoundaryDetection",
    "FlatRectification",
    "detect_page_boundary",
    "homography_from_points",
    "measure_page_rectangularity",
    "order_quad",
    "rectify_flat",
]
