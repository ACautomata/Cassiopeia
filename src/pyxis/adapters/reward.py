"""Reward metric adapters: paired page error and unpaired degradation estimates."""

from __future__ import annotations

import math

import cv2
import numpy as np

from cassiopeia.geom.homography import PageBoundaryDetector, PageQuad
from pyxis.adapters.degradation import RestorationTarget
from pyxis.core.degradation import RemainingDegradation
from pyxis.core.reward import PairedPageError


class PageContentStatistics:
    """Image statistics used by paired content/structure error metrics."""

    def gray(self, rgb: np.ndarray) -> np.ndarray:
        return (
            cv2.cvtColor(np.asarray(rgb)[:, :, :3], cv2.COLOR_RGB2GRAY).astype(
                np.float32
            )
            / 255.0
        )

    def edge_magnitude(self, gray: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return np.clip(np.hypot(gx, gy) / 4.0, 0.0, 1.0)

    def canvas_penalty(self, original_shape, page_shape) -> float:
        if tuple(original_shape[:2]) == tuple(page_shape[:2]):
            return 0.0
        area_ratio = (page_shape[0] * page_shape[1]) / float(
            original_shape[0] * original_shape[1]
        )
        aspect_original = original_shape[1] / float(original_shape[0])
        aspect_page = page_shape[1] / float(page_shape[0])
        return abs(math.log(area_ratio)) + abs(math.log(aspect_page / aspect_original))

    def paired_content_error(
        self, candidate: np.ndarray, reference: np.ndarray
    ) -> float:
        ref_h, ref_w = reference.shape[:2]
        cand = np.asarray(candidate)[:, :, :3]
        if cand.shape[:2] != (ref_h, ref_w):
            cand = cv2.resize(cand, (ref_w, ref_h), interpolation=cv2.INTER_AREA)
        gray_c = self.gray(cand)
        gray_r = self.gray(reference)
        sigma = max(1.0, min(ref_h, ref_w) / 64.0)
        lum_err = float(
            np.mean(
                np.abs(
                    cv2.GaussianBlur(gray_c, (0, 0), sigma)
                    - cv2.GaussianBlur(gray_r, (0, 0), sigma)
                )
            )
        )
        edge_err = float(
            np.mean(np.abs(self.edge_magnitude(gray_c) - self.edge_magnitude(gray_r)))
        )
        ink_c = float(np.mean(gray_c < 0.5))
        ink_r = float(np.mean(gray_r < 0.5))
        ink_err = min(abs(ink_c - ink_r) / (ink_r + 1e-6), 2.0)
        return 0.4 * lum_err + 0.4 * edge_err + 0.2 * ink_err


class UnpairedDegradationEstimator:
    """Estimate remaining geometry, photometric and content degradation.

    Delegates to the unified restoration target shared by every tool: geometry
    from page-boundary evidence, photometric degradation from illumination and
    contrast analysis, and content preservation relative to the original page.
    """

    def __init__(self, target: RestorationTarget | None = None):
        self.target = target or RestorationTarget()

    def estimate(
        self,
        page: np.ndarray,
        *,
        original: np.ndarray | None = None,
    ) -> RemainingDegradation:
        return self.target.measure(page, original=original)


class PairedPageErrorMetric:
    """Paired page error in the unified reference coordinate system.

    Geometry compares the candidate's page-boundary quad against the reference
    page's boundary quad after mapping the candidate into the reference canvas,
    so cropping, resizing or deleting hard regions cannot lower the error.
    Content/structure compares low-frequency luminance, edge maps and ink
    coverage in the reference canvas; canvas penalises any size or aspect
    change.
    """

    def __init__(self, statistics: PageContentStatistics | None = None):
        self.statistics = statistics or PageContentStatistics()

    def aligned_geometry_error(
        self, candidate: np.ndarray, reference: np.ndarray
    ) -> float:
        ref_h, ref_w = reference.shape[:2]
        cand = np.asarray(candidate)[:, :, :3]
        if cand.shape[:2] != (ref_h, ref_w):
            cand = cv2.resize(cand, (ref_w, ref_h), interpolation=cv2.INTER_AREA)
        frame = np.array(
            [[0.0, 0.0], [ref_w, 0.0], [ref_w, ref_h], [0.0, ref_h]], dtype=float
        )
        ref_boundary = PageBoundaryDetector(None).detect(reference)
        if ref_boundary.found and ref_boundary.quad is not None:
            ref_quad = PageQuad.from_points(ref_boundary.quad).corners
        else:
            ref_quad = frame
        cand_boundary = PageBoundaryDetector(None).detect(cand)
        if cand_boundary.found and cand_boundary.quad is not None:
            cand_quad = PageQuad.from_points(cand_boundary.quad).corners
        else:
            cand_quad = frame
        diagonal = math.hypot(ref_w, ref_h)
        return float(np.mean(np.linalg.norm(cand_quad - ref_quad, axis=1)) / diagonal)

    def error(self, candidate: np.ndarray, reference: np.ndarray) -> PairedPageError:
        cand = np.asarray(candidate)[:, :, :3]
        ref = np.asarray(reference)[:, :, :3]
        geometry = self.aligned_geometry_error(cand, ref)
        content = self.statistics.paired_content_error(cand, ref)
        canvas = self.statistics.canvas_penalty(ref.shape, cand.shape)
        return PairedPageError(geometry=geometry, content=content, canvas=canvas)
