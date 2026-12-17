"""Outer content-preservation measure shared by tools and unpaired reward.

The penalty is invariant to the transformations a legitimate restoration tool
performs: global ink/edge statistics survive geometric rectification, and
illumination-normalised statistics plus scale-invariant chroma survive
photometric correction. Erasing, blurring, inverting, cropping or changing the
canvas still raises the penalty.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from pyxis.adapters.photometric import (
    IlluminationFieldEstimator,
    PageRegionMask,
)


class ContentPreservation:
    """Measure content damage of a candidate page relative to the original page."""

    def _gray(self, rgb: np.ndarray) -> np.ndarray:
        return rgb.astype(np.float32) @ np.array(
            [0.299, 0.587, 0.114], dtype=np.float32
        )

    def _edge_magnitude(self, gray: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return np.clip(np.hypot(gx, gy) / 4.0, 0.0, 1.0)

    def _normalized_gray(self, rgb: np.ndarray) -> np.ndarray:
        gray = self._gray(rgb)
        field = IlluminationFieldEstimator().estimate(rgb)
        if field is None:
            return gray / 255.0
        return np.clip(gray / np.maximum(field, 1.0), 0.0, 1.5)

    def _region_mask(self, rgb: np.ndarray) -> np.ndarray:
        gray = self._gray(rgb)
        corners = np.concatenate(
            (
                gray[:4, :4].ravel(), gray[:4, -4:].ravel(),
                gray[-4:, :4].ravel(), gray[-4:, -4:].ravel(),
            )
        )
        if float(corners.mean()) < 110.0 and float(corners.std()) < 25.0:
            return PageRegionMask.of(rgb)
        return np.ones(gray.shape, dtype=bool)

    def _statistics(self, rgb: np.ndarray) -> tuple[float, float, np.ndarray]:
        mask = self._region_mask(rgb)
        normalized = self._normalized_gray(rgb)
        ink = float(np.mean(normalized[mask] < 0.7))
        edge = float(np.mean(self._edge_magnitude(normalized)[mask]))
        gray = self._gray(rgb)
        smooth = cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), 1.5)
        saturation = smooth.max(axis=2) - smooth.min(axis=2)
        field = IlluminationFieldEstimator().estimate(rgb)
        paper_limit = field * 0.85 if field is not None else gray * 0.0 + 200.0
        colored = mask & (gray < paper_limit) & (saturation > 25.0) & (gray > 40.0)
        if colored.sum() > 0.001 * mask.sum():
            r = smooth[..., 0][colored]
            g = smooth[..., 1][colored]
            b = smooth[..., 2][colored]
            lum = max(float((0.299 * r + 0.587 * g + 0.114 * b).mean()), 1.0)
            chroma = np.array(
                [float((r - g).mean()) / lum, float((b - g).mean()) / lum]
            )
        else:
            chroma = np.zeros(2)
        return ink, edge, chroma

    def _canvas_penalty(self, original_shape, page_shape) -> float:
        if tuple(original_shape[:2]) == tuple(page_shape[:2]):
            return 0.0
        area_ratio = (page_shape[0] * page_shape[1]) / float(
            original_shape[0] * original_shape[1]
        )
        aspect_original = original_shape[1] / float(original_shape[0])
        aspect_page = page_shape[1] / float(page_shape[0])
        return abs(math.log(area_ratio)) + abs(math.log(aspect_page / aspect_original))

    def penalty(self, original: np.ndarray, page: np.ndarray) -> float:
        original_rgb = np.asarray(original)[:, :, :3]
        return self.penalty_with_statistics(
            original_rgb, page, self._statistics(original_rgb)
        )

    def penalty_with_statistics(self, original, page, original_statistics) -> float:
        original_rgb = np.asarray(original)[:, :, :3]
        page_rgb = np.asarray(page)[:, :, :3]
        canvas = self._canvas_penalty(original_rgb.shape, page_rgb.shape)
        if page_rgb.shape[:2] != original_rgb.shape[:2]:
            page_rgb = cv2.resize(
                page_rgb,
                (original_rgb.shape[1], original_rgb.shape[0]),
                interpolation=cv2.INTER_AREA,
            )
        ink_o, edge_o, color_o = original_statistics
        ink_f, edge_f, color_f = self._statistics(page_rgb)
        eps = 1e-6
        ink_loss = max(0.0, ink_o - ink_f - 0.2 * ink_o) / (ink_o + eps)
        # Ink appearing without a matching edge-density increase indicates
        # zoom/crop/inversion damage rather than legitimate contrast recovery.
        ink_excess = 0.0
        if (
            ink_f > 1.5 * ink_o + 0.005
            and 0.95 * edge_o <= edge_f <= 1.3 * edge_o
        ):
            ink_excess = min(2.0, max(0.0, ink_f - 1.5 * ink_o) / (ink_o + eps))
        # Resampling during geometric rectification softens glyph edges, so only
        # edge loss beyond a third of the original density counts as damage.
        edge_loss = max(0.0, edge_o - edge_f - 0.35 * edge_o) / (edge_o + eps)
        color_shift = float(np.mean(np.abs(color_f - color_o)))
        return (
            0.4 * ink_loss
            + 0.2 * ink_excess
            + 0.4 * edge_loss
            + 0.5 * color_shift
            + canvas
        )


class CachedContentPreservation:
    """Session-scoped original statistics behind the content-measure interface."""

    def __init__(self):
        self._original = None
        self._statistics = None
        self._measure = ContentPreservation()

    def penalty(self, original: np.ndarray, page: np.ndarray) -> float:
        if self._original is None or not np.array_equal(self._original, original):
            self._original = np.array(original, copy=True)
            self._statistics = self._measure._statistics(self._original)
        return self._measure.penalty_with_statistics(
            self._original, page, self._statistics
        )

    def reset(self) -> None:
        self._original = None
        self._statistics = None
