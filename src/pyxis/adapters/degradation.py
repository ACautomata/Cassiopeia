"""Remaining-degradation estimator adapter (geometric component for this slice)."""

from __future__ import annotations

import math

import numpy as np

from cassiopeia.cues import CueResult, get_backend
from cassiopeia.geom.crease import detect_crease_evidence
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
      curved pages have a non-constant height profile);
    * crease deviation: dual-evidence crease strength (in-page ridge plus
      opposite text-line curvature signs across the ridge).

    A page with no detectable boundary/curves has no measurable geometric
    degradation.
    """

    def __init__(self, config=None):
        self.config = config
        self._cue_backend = None

    def _cues(self, page_rgb: np.ndarray):
        if self._cue_backend is None:
            self._cue_backend = get_backend(cfg=self.config)
        bgr = np.ascontiguousarray(np.asarray(page_rgb)[:, :, :3][:, :, ::-1])
        try:
            return self._cue_backend.extract(bgr, self.config)
        except Exception:
            return CueResult(backend=getattr(self._cue_backend, "name", "unknown"))

    def crease_evidence(self, page_rgb: np.ndarray) -> float:
        """Crease-specific geometric evidence (0 when no crease is detected)."""
        rgb = np.asarray(page_rgb)
        evidence = detect_crease_evidence(rgb, self._cues(rgb), self.config)
        if not evidence.get("crease_detected"):
            return 0.0
        value = max(
            abs(float(evidence.get("curvature_left", 0.0))),
            abs(float(evidence.get("curvature_right", 0.0))),
        )
        if not math.isfinite(value):
            return 0.0
        return max(0.0, value)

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
        crease = self.crease_evidence(rgb)
        geometry = max(planar, curved, crease)
        if not math.isfinite(geometry):
            geometry = 0.0
        return RemainingDegradation(geometry=max(0.0, geometry))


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
        from pyxis.adapters.photometric import photometric_degradation

        return photometric_degradation(page_rgb, config=self.config)

    def estimate(self, page_rgb: np.ndarray) -> RemainingDegradation:
        parts = self.components(page_rgb)
        return RemainingDegradation(photometric=float(parts["total"]))
