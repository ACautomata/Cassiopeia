"""Remaining-degradation estimator adapter (geometric component for this slice)."""

from __future__ import annotations

import math

import numpy as np

from cassiopeia.geom.homography import detect_page_boundary, order_quad
from pyxis.adapters.photometric import photometric_degradation
from pyxis.core.degradation import RemainingDegradation


class BoundaryDegradationEstimator:
    """Estimate geometric degradation from page-boundary quad deviation.

    A page whose detected boundary quad deviates from the output frame has
    remaining perspective degradation proportional to the normalized corner
    deviation. No detectable boundary means no measurable geometric degradation.
    """

    def __init__(self, config=None):
        self.config = config

    def estimate(self, page_rgb: np.ndarray) -> RemainingDegradation:
        rgb = np.asarray(page_rgb)
        boundary = detect_page_boundary(rgb, self.config)
        if not boundary.found or boundary.quad is None:
            return RemainingDegradation()
        height, width = rgb.shape[:2]
        quad = order_quad(boundary.quad)
        frame = np.array(
            [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]], dtype=float
        )
        diagonal = math.hypot(width, height)
        geometry = float(np.mean(np.linalg.norm(quad - frame, axis=1)) / diagonal)
        return RemainingDegradation(geometry=geometry)


class PhotometricDegradationEstimator:
    """Reference-free photometric degradation estimator.

    The photometric component is the sum of illumination unevenness, contrast
    deficit, paper brightness deficit and paper noise. Content penalty is not
    an absolute page property; it is computed by the photo tool relative to the
    page before the candidate is applied.
    """

    def __init__(self, config=None):
        self.config = config

    def components(self, page_rgb: np.ndarray) -> dict:
        return photometric_degradation(page_rgb, config=self.config)

    def estimate(self, page_rgb: np.ndarray) -> RemainingDegradation:
        parts = self.components(page_rgb)
        return RemainingDegradation(photometric=float(parts["total"]))
