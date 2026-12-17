"""Shared boundary-curve spline model used by unroll and crease adapters."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline


class BoundaryCurveSplines:
    """Cubic splines for the top, bottom and centre boundary curves of a page."""

    def __init__(self, xs, y_top, y_bottom):
        self.xs = np.asarray(xs, dtype=float)
        self.y_top = np.asarray(y_top, dtype=float)
        self.y_bottom = np.asarray(y_bottom, dtype=float)
        self.top_spline = CubicSpline(self.xs, self.y_top, extrapolate=True)
        self.bottom_spline = CubicSpline(self.xs, self.y_bottom, extrapolate=True)
        self.center_spline = CubicSpline(
            self.xs, 0.5 * (self.y_top + self.y_bottom), extrapolate=True
        )
