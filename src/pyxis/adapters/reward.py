"""Reward metric adapters: paired page error and unpaired degradation estimates."""

from __future__ import annotations

import math

import cv2
import numpy as np

from cassiopeia.geom.homography import detect_page_boundary, order_quad
from pyxis.adapters.degradation import BoundaryDegradationEstimator
from pyxis.core.degradation import RemainingDegradation
from pyxis.core.reward import PairedPageError


def _gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.asarray(rgb)[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def _edge_magnitude(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.clip(np.hypot(gx, gy) / 4.0, 0.0, 1.0)


def _content_mask(rgb: np.ndarray) -> np.ndarray | None:
    """Mask of the detected page region, excluding the canvas background border."""
    height, width = rgb.shape[:2]
    boundary = detect_page_boundary(rgb, None)
    if not boundary.found or boundary.quad is None:
        return None
    quad = order_quad(boundary.quad)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 1)
    kernel = max(3, int(min(height, width) / 50) | 1)
    mask = cv2.erode(mask, np.ones((kernel, kernel), dtype=np.uint8))
    if float(mask.mean()) < 0.05:
        return None
    return mask.astype(bool)


def _content_stats(rgb: np.ndarray) -> tuple[float, float, np.ndarray]:
    rgb = np.asarray(rgb)[:, :, :3]
    gray = _gray(rgb)
    mask = _content_mask(rgb)
    if mask is None:
        ink = float(np.mean(gray < 0.5))
        edge = float(np.mean(_edge_magnitude(gray)))
        color = rgb.reshape(-1, 3).mean(axis=0).astype(np.float32) / 255.0
        return ink, edge, color
    ink = float(np.mean(gray[mask] < 0.5))
    edge = float(np.mean(_edge_magnitude(gray)[mask]))
    color = rgb[mask].mean(axis=0).astype(np.float32) / 255.0
    return ink, edge, color


def _canvas_penalty(original_shape, page_shape) -> float:
    if tuple(original_shape[:2]) == tuple(page_shape[:2]):
        return 0.0
    area_ratio = (page_shape[0] * page_shape[1]) / float(original_shape[0] * original_shape[1])
    aspect_original = original_shape[1] / float(original_shape[0])
    aspect_page = page_shape[1] / float(page_shape[0])
    return abs(math.log(area_ratio)) + abs(math.log(aspect_page / aspect_original))


def _photometric_error(rgb: np.ndarray) -> float:
    rgb = np.asarray(rgb)[:, :, :3]
    gray = _gray(rgb)
    height, width = gray.shape[:2]
    kernel = max(3, int(min(height, width) / 20) | 1)
    background = cv2.dilate(gray, np.ones((kernel, kernel), dtype=np.uint8))
    background = cv2.GaussianBlur(background, (0, 0), kernel / 2.0)
    mask = _content_mask(rgb)
    bg_values = background[mask] if mask is not None else background.ravel()
    gray_values = gray[mask] if mask is not None else gray.ravel()
    mean_bg = float(bg_values.mean())
    nonuniformity = float(bg_values.std() / (mean_bg + 1e-6))

    ink, edge, _ = _content_stats(rgb)
    has_content = ink > 0.002 or edge > 0.01
    contrast = float(np.percentile(gray_values, 99) - np.percentile(gray_values, 1))
    contrast_deficit = max(0.0, 0.4 - contrast) / 0.4 if has_content else 0.0
    return 0.5 * min(nonuniformity, 1.0) + 0.5 * contrast_deficit


def _content_penalty(original: np.ndarray, page: np.ndarray) -> float:
    ink_o, edge_o, color_o = _content_stats(original)
    ink_f, edge_f, color_f = _content_stats(page)
    eps = 1e-6
    ink_loss = max(0.0, ink_o - ink_f - 0.2 * ink_o) / (ink_o + eps)
    edge_loss = max(0.0, edge_o - edge_f - 0.2 * edge_o) / (edge_o + eps)
    edge_excess = max(0.0, edge_f - 1.5 * edge_o) / (edge_o + eps)
    color_shift = float(np.mean(np.abs(color_f - color_o)))
    canvas = _canvas_penalty(original.shape, page.shape)
    return (
        0.4 * ink_loss
        + 0.4 * edge_loss
        + 0.2 * edge_excess
        + 0.5 * color_shift
        + canvas
    )


class UnpairedDegradationEstimator:
    """Estimate remaining geometry, photometric and content degradation.

    Geometry comes from page-boundary quad deviation. Photometric degradation
    measures background illumination non-uniformity and contrast deficit.
    Content preservation compares ink, edge and colour statistics against the
    original page, so erasing, blurring, cropping or changing the canvas adds
    penalty instead of reward.
    """

    def __init__(self, boundary_estimator: BoundaryDegradationEstimator | None = None):
        self.boundary_estimator = boundary_estimator or BoundaryDegradationEstimator()

    def estimate(
        self,
        page: np.ndarray,
        *,
        original: np.ndarray | None = None,
    ) -> RemainingDegradation:
        rgb = np.asarray(page)
        geometry = self.boundary_estimator.estimate(rgb).geometry
        photometric = _photometric_error(rgb)
        content = 0.0 if original is None else _content_penalty(np.asarray(original), rgb)
        return RemainingDegradation(
            geometry=float(geometry),
            photometric=float(photometric),
            content=float(content),
        )


def _paired_content_error(candidate: np.ndarray, reference: np.ndarray) -> float:
    ref_h, ref_w = reference.shape[:2]
    cand = np.asarray(candidate)[:, :, :3]
    if cand.shape[:2] != (ref_h, ref_w):
        cand = cv2.resize(cand, (ref_w, ref_h), interpolation=cv2.INTER_AREA)
    gray_c = _gray(cand)
    gray_r = _gray(reference)
    sigma = max(1.0, min(ref_h, ref_w) / 64.0)
    lum_err = float(
        np.mean(
            np.abs(
                cv2.GaussianBlur(gray_c, (0, 0), sigma)
                - cv2.GaussianBlur(gray_r, (0, 0), sigma)
            )
        )
    )
    edge_err = float(np.mean(np.abs(_edge_magnitude(gray_c) - _edge_magnitude(gray_r))))
    ink_c = float(np.mean(gray_c < 0.5))
    ink_r = float(np.mean(gray_r < 0.5))
    ink_err = min(abs(ink_c - ink_r) / (ink_r + 1e-6), 2.0)
    return 0.4 * lum_err + 0.4 * edge_err + 0.2 * ink_err


class PairedPageErrorMetric:
    """Paired page error in the reference coordinate system.

    Geometry is page-boundary deviation from the output frame; content/structure
    compares low-frequency luminance, edge maps and ink coverage after mapping
    the candidate into the reference canvas; canvas penalises any size or aspect
    change so cropping or resizing cannot improve the score.
    """

    def __init__(self, boundary_estimator: BoundaryDegradationEstimator | None = None):
        self.boundary_estimator = boundary_estimator or BoundaryDegradationEstimator()

    def error(self, candidate: np.ndarray, reference: np.ndarray) -> PairedPageError:
        cand = np.asarray(candidate)[:, :, :3]
        ref = np.asarray(reference)[:, :, :3]
        geometry = float(self.boundary_estimator.estimate(cand).geometry)
        content = _paired_content_error(cand, ref)
        canvas = _canvas_penalty(ref.shape, cand.shape)
        return PairedPageError(geometry=geometry, content=content, canvas=canvas)
