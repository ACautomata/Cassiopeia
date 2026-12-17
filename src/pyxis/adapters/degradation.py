"""Remaining-degradation estimators and the unified restoration target."""

from __future__ import annotations

import math

import numpy as np

from cassiopeia.geom.crease import CreaseEvidenceDetector
from cassiopeia.geom.homography import PageBoundaryDetector, PageQuad
from cassiopeia.geom.unroll import BoundaryCurveExtractor
from pyxis.adapters.content import ContentPreservation
from pyxis.adapters.cues import CueExtractor
from pyxis.adapters.photometric import PhotometricDegradationAnalyzer
from pyxis.core.degradation import RemainingDegradation


class BoundaryDegradationEstimator:
    """Estimate geometric degradation from the page boundary.

    Three complementary cues are combined (higher wins):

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
        self._cue_extractor = CueExtractor(config)

    def crease_evidence(self, page_rgb: np.ndarray) -> float:
        """Crease-specific geometric evidence (0 when no crease is detected)."""
        rgb = np.asarray(page_rgb)
        evidence = CreaseEvidenceDetector(self.config).detect(
            rgb, self._cue_extractor.extract(rgb)
        )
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
        curves = BoundaryCurveExtractor(self.config).extract(np.asarray(page_rgb))
        if curves is None:
            return 0.0
        value = max(float(curves.height_sag), float(curves.height_linear_residual))
        if not math.isfinite(value):
            return 0.0
        return max(0.0, value)

    def estimate(self, page_rgb: np.ndarray) -> RemainingDegradation:
        rgb = np.asarray(page_rgb)
        planar = 0.0
        boundary = PageBoundaryDetector(self.config).detect(rgb)
        if boundary.found and boundary.quad is not None:
            height, width = rgb.shape[:2]
            quad = PageQuad.from_points(boundary.quad).corners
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
    an absolute page property; it is computed by the unified restoration target
    relative to the original page.
    """

    def __init__(self, config=None):
        self.config = config
        self._analyzer = PhotometricDegradationAnalyzer()

    def components(self, page_rgb: np.ndarray) -> dict:
        return self._analyzer.measure(page_rgb, config=self.config)

    def estimate(self, page_rgb: np.ndarray) -> RemainingDegradation:
        parts = self.components(page_rgb)
        return RemainingDegradation(photometric=float(parts["total"]))


class RestorationTarget:
    """The single restoration objective shared by every tool and unpaired reward.

    The target is the sum of remaining geometric degradation, remaining
    photometric degradation and a content-preservation penalty relative to the
    original page. Tools may only commit a candidate that strictly lowers this
    total without damaging content.
    """

    def __init__(
        self,
        boundary_estimator: BoundaryDegradationEstimator | None = None,
        photometric_estimator: PhotometricDegradationEstimator | None = None,
        content_preservation: ContentPreservation | None = None,
    ):
        self.boundary_estimator = boundary_estimator or BoundaryDegradationEstimator()
        self.photometric_estimator = (
            photometric_estimator or PhotometricDegradationEstimator()
        )
        self.content_preservation = content_preservation or ContentPreservation()

    def measure(
        self, page, *, original=None
    ) -> RemainingDegradation:
        rgb = np.asarray(page)
        geometry = self.boundary_estimator.estimate(rgb).geometry
        photometric = self.photometric_estimator.estimate(rgb).photometric
        content = (
            0.0
            if original is None
            else self.content_preservation.penalty(np.asarray(original), rgb)
        )
        return RemainingDegradation(
            geometry=float(geometry),
            photometric=float(photometric),
            content=float(content),
        )
