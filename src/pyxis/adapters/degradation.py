"""Remaining-degradation estimator adapter (geometric component for this slice)."""

from __future__ import annotations

import math

import numpy as np

from cassiopeia.geom.homography import detect_page_boundary, order_quad
from cassiopeia.geom.unroll import extract_boundary_curves
from pyxis.core.degradation import RemainingDegradation


class BoundaryDegradationEstimator:
    """Estimate geometric degradation from the page boundary.

    Two complementary cues are combined (higher wins):

    * planar perspective deviation: the detected page-boundary quad's corner
      deviation from the output frame;
    * curved-surface deviation: relative sag and linear residual of the
      measured page height profile along the page width (vertical-ruling
      curved pages have a non-constant height profile).

    A page with no detectable boundary/curves has no measurable geometric
    degradation.
    """

    def __init__(self, config=None):
        self.config = config

    def curved_evidence(self, page_rgb: np.ndarray) -> float:
        """Relative curved-boundary evidence (0 when no boundary curves exist)."""
        curves = extract_boundary_curves(np.asarray(page_rgb), self.config)
        if curves is None:
            return 0.0
        value = max(float(curves.height_sag), float(curves.height_linear_residual))
        if not math.isfinite(value):
            return 0.0
        return max(0.0, value)

    def estimate(self, page_rgb: np.ndarray) -> RemainingDegradation:
        rgb = np.asarray(page_rgb)
        planar = 0.0
        boundary = detect_page_boundary(rgb, self.config)
        if boundary.found and boundary.quad is not None:
            height, width = rgb.shape[:2]
            quad = order_quad(boundary.quad)
            frame = np.array(
                [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]], dtype=float
            )
            diagonal = math.hypot(width, height)
            planar = float(np.mean(np.linalg.norm(quad - frame, axis=1)) / diagonal)
        curved = self.curved_evidence(rgb)
        geometry = max(planar, curved)
        if not math.isfinite(geometry):
            geometry = 0.0
        return RemainingDegradation(geometry=max(0.0, geometry))
