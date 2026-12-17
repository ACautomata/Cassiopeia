"""Reference-free photometric estimation, content preservation and operators.

All operations work on RGB uint8 page images. Photometric processing is only
applied inside the detected page region (the full frame when no page boundary
is detectable), so the dark canvas outside a deformed page is left untouched
and page geometry is never modified.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from cassiopeia.geom.homography import PageBoundaryDetector, PageQuad
from pyxis.core.plan import PhotometricOp

DEFAULTS = {
    "block_size": 16,
    "photo_min_std": 4.0,
    "photo_max_std": 60.0,
    "photo_max_range": 140.0,
    "photo_min_nonpaper_fraction": 0.7,
    "photo_max_paper_fraction": 0.1,
    "photo_grow_iterations": 3,
    "photo_paper_margin_frac": 0.05,
    "photo_paper_min_margin": 6.0,
    "field_block_percentile": 85.0,
    "field_grid_divisor": 40,
    "field_iterations": 6,
    "min_contrast_span": 160.0,
    "paper_target": 200.0,
    "noise_sigma": 1.5,
    "unevenness_threshold": 0.04,
    "contrast_threshold": 0.04,
    "paper_threshold": 0.04,
    "noise_threshold": 0.012,
    "contrast_low_percentile": 1.0,
    "contrast_high_percentile": 99.5,
    "denoise_diameter": 5,
    "denoise_sigma_color": 25.0,
    "denoise_sigma_space": 3.0,
    "content_ink_retention": 0.75,
    "content_ink_ratio_floor": 0.6,
    "content_photo_contrast_ratio": 0.85,
    "content_color_saturation": 25.0,
    "content_color_min_luminance": 40.0,
    "content_color_cast_limit": 0.08,
    "content_structure_corr": 0.9,
    "content_limit": 0.05,
    "candidate_content_limit": 0.02,
}


class PhotometricSettings:
    """Resolve photometric configuration defaults and compute page luminance."""

    @staticmethod
    def merged(config=None) -> dict:
        merged = dict(DEFAULTS)
        if config:
            merged.update(config)
        return merged

    @staticmethod
    def luminance(rgb) -> np.ndarray:
        return rgb.astype(np.float32) @ np.array(
            [0.299, 0.587, 0.114], dtype=np.float32
        )


class PageForeground:
    """Conservative shared fallback for a paper foreground on dark canvas."""

    def mask(self, rgb: np.ndarray) -> np.ndarray:
        gray = PhotometricSettings.luminance(rgb)
        corners = (
            gray[:4, :4], gray[:4, -4:], gray[-4:, :4], gray[-4:, -4:]
        )
        corner_values = np.concatenate([corner.ravel() for corner in corners])
        if not (
            float(corner_values.mean()) < 110.0
            and float(corner_values.std()) < 25.0
        ):
            return np.ones(gray.shape, dtype=bool)
        dark = [corner for corner in corners if float(corner.mean()) < 110.0]
        if not dark:
            return np.ones(gray.shape, dtype=bool)
        corner_backgrounds = [float(corner.mean()) for corner in dark]
        background = float(np.median(corner_backgrounds))
        difference = np.max(
            np.abs(rgb.astype(np.float32) - float(background)), axis=2
        )
        candidate = difference > 30.0
        return candidate if candidate.mean() > 0.1 else np.ones(gray.shape, bool)


class PageRegionMask:
    """Boolean mask of the page interior, with shared foreground fallback."""

    @staticmethod
    def of(rgb, config=None) -> np.ndarray:
        rgb = np.asarray(rgb, dtype=np.uint8)
        height, width = rgb.shape[:2]
        mask = np.ones((height, width), dtype=bool)
        boundary_cfg = None
        if config and isinstance(config.get("boundary"), dict):
            boundary_cfg = config["boundary"]
        boundary = PageBoundaryDetector(boundary_cfg).detect(rgb)
        if boundary.found and boundary.quad is not None:
            quad = np.round(PageQuad.from_points(boundary.quad).corners).astype(
                np.int32
            )
            filled = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(filled, [quad], 1)
            mask = filled.astype(bool)
        else:
            mask = PageForeground().mask(rgb)
        return mask


class BlockGrid:
    """Split a gray image and its region mask into padded square blocks."""

    @staticmethod
    def split(gray, region_mask, block):
        height, width = gray.shape
        gh = (height + block - 1) // block
        gw = (width + block - 1) // block
        pad_h, pad_w = gh * block - height, gw * block - width
        padded = cv2.copyMakeBorder(gray, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
        padded_mask = cv2.copyMakeBorder(
            region_mask.astype(np.uint8), 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE
        )
        blocks = (
            padded.astype(np.float32)
            .reshape(gh, block, gw, block)
            .transpose(0, 2, 1, 3)
            .reshape(gh, gw, block * block)
        )
        mask_blocks = (
            padded_mask.astype(np.float32)
            .reshape(gh, block, gw, block)
            .transpose(0, 2, 1, 3)
            .reshape(gh, gw, block * block)
        )
        return blocks, mask_blocks, gh, gw


class IlluminationFieldEstimator:
    """Robust smooth paper-level illumination field (quadratic surface fit).

    A high percentile of lightly smoothed blocks estimates the local paper
    level (ignoring thin ink strokes); a quadratic surface is fitted to the
    upper envelope with asymmetric reweighting so continuous-tone photo regions
    (which sit below the paper level) do not pull the field down. Returns a
    float32 (H, W) field clipped to >= 1, or ``None`` if the region is too
    small to fit.
    """

    def estimate(self, rgb, region_mask=None, config=None):
        cfg = PhotometricSettings.merged(config)
        rgb = np.asarray(rgb, dtype=np.uint8)
        if region_mask is None:
            region_mask = PageRegionMask.of(rgb, cfg)
        gray = PhotometricSettings.luminance(rgb)
        height, width = gray.shape
        if region_mask.sum() < 64:
            return None
        smoothed = cv2.GaussianBlur(gray, (0, 0), 1.5)
        step = max(4, min(height, width) // int(cfg["field_grid_divisor"]))
        block = max(8, 2 * step)
        blocks, mask_blocks, gh, gw = BlockGrid.split(smoothed, region_mask, block)
        inside = mask_blocks.mean(axis=2) > 0.5
        if inside.sum() < 12:
            return None
        levels = np.percentile(
            blocks, float(cfg["field_block_percentile"]), axis=2
        ).astype(np.float64)
        gy, gx = np.where(inside)
        vals = levels[gy, gx]
        cy = gy * block + block / 2.0
        cx = gx * block + block / 2.0
        xn = (cx / max(width - 1, 1)) * 2.0 - 1.0
        yn = (cy / max(height - 1, 1)) * 2.0 - 1.0
        design = np.stack(
            [np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn], axis=1
        )
        weights = np.ones_like(vals)
        coef = None
        for _ in range(int(cfg["field_iterations"])):
            coef, *_ = np.linalg.lstsq(
                design * weights[:, None], vals * weights, rcond=None
            )
            pred = design @ coef
            resid = vals - pred
            margin = np.maximum(3.0, 0.03 * np.maximum(pred, 1.0))
            weights = np.where(resid >= -margin, 1.0, 0.05)
        if coef is None or not np.all(np.isfinite(coef)):
            return None
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        xn_f = (xx / max(width - 1, 1)) * 2.0 - 1.0
        yn_f = (yy / max(height - 1, 1)) * 2.0 - 1.0
        field = (
            coef[0]
            + coef[1] * xn_f
            + coef[2] * yn_f
            + coef[3] * xn_f * xn_f
            + coef[4] * xn_f * yn_f
            + coef[5] * yn_f * yn_f
        )
        return np.maximum(field.astype(np.float32), 1.0)


class PhotoRegionDetector:
    """Boolean mask of continuous-tone photo regions on the normalized page.

    The page is first normalized by the illumination field so paper is uniform
    bright and text is bimodal dark-on-bright; continuous-tone photo blocks are
    then separated from text blocks by their paper fraction and tonal spread.
    """

    def detect(self, gray, region_mask, field, config=None):
        cfg = PhotometricSettings.merged(config)
        height, width = gray.shape
        block = max(4, int(cfg["block_size"]))
        normalized = np.clip(gray / np.maximum(field, 1.0) * 255.0, 0.0, 255.0)
        smoothed = cv2.GaussianBlur(normalized, (0, 0), 1.5)
        blocks, mask_blocks, gh, gw = BlockGrid.split(smoothed, region_mask, block)
        inside = mask_blocks.mean(axis=2) > 0.5
        if not inside.any():
            return np.zeros((height, width), dtype=bool)

        values = smoothed[region_mask]
        paper = float(np.percentile(values, 95))
        ink = float(np.percentile(values, 5))
        span = max(paper - ink, 1.0)
        margin = max(
            float(cfg["photo_paper_min_margin"]),
            float(cfg["photo_paper_margin_frac"]) * span,
        )
        paper_cut = paper - margin
        paper_fraction = (blocks >= paper_cut).mean(axis=2)
        nonpaper = 1.0 - paper_fraction
        std = blocks.std(axis=2)
        value_range = blocks.max(axis=2) - blocks.min(axis=2)
        candidate = (
            inside
            & (nonpaper >= float(cfg["photo_min_nonpaper_fraction"]))
            & (paper_fraction <= float(cfg["photo_max_paper_fraction"]))
            & (std >= float(cfg["photo_min_std"]))
            & (std <= float(cfg["photo_max_std"]))
            & (value_range <= float(cfg["photo_max_range"]))
        )
        mask = ndimage.binary_fill_holes(candidate)
        grow_ok = inside & (paper_fraction <= 0.85) & (nonpaper >= 0.15)
        kernel = np.ones((3, 3), np.uint8)
        for _ in range(int(cfg["photo_grow_iterations"])):
            grown = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool) & grow_ok & ~mask
            if not grown.any():
                break
            mask = mask | grown
        mask = ndimage.binary_fill_holes(mask)
        full = np.kron(mask.astype(np.uint8), np.ones((block, block), np.uint8))[
            :height, :width
        ]
        return full.astype(bool) & region_mask


@dataclass(frozen=True)
class PagePhotometricAnalysis:
    """Illumination field, photo mask and paper mask for one page."""

    rgb: np.ndarray
    gray: np.ndarray
    region_mask: np.ndarray
    field: np.ndarray
    photo_mask: np.ndarray
    paper_mask: np.ndarray

    @classmethod
    def of(cls, rgb, region_mask=None, config=None) -> "PagePhotometricAnalysis | None":
        cfg = PhotometricSettings.merged(config)
        rgb = np.asarray(rgb, dtype=np.uint8)
        if region_mask is None:
            region_mask = PageRegionMask.of(rgb, cfg)
        gray = PhotometricSettings.luminance(rgb)
        field = IlluminationFieldEstimator().estimate(rgb, region_mask, cfg)
        if field is None:
            return None
        photo_mask = PhotoRegionDetector().detect(gray, region_mask, field, cfg)
        paper_mask = region_mask & ~photo_mask
        if paper_mask.mean() < 0.05:
            return None
        return cls(
            rgb=rgb,
            gray=gray,
            region_mask=region_mask,
            field=field,
            photo_mask=photo_mask,
            paper_mask=paper_mask,
        )


class PhotometricDegradationAnalyzer:
    """Estimate reference-free photometric degradation components.

    Returns a dict with ``unevenness``, ``contrast``, ``paper``, ``noise`` and
    ``total`` (non-negative, lower is better) plus ``applicable``.
    """

    def measure(self, rgb, region_mask=None, config=None) -> dict:
        cfg = PhotometricSettings.merged(config)
        analysis = PagePhotometricAnalysis.of(rgb, region_mask, cfg)
        if analysis is None:
            return {
                "applicable": False,
                "unevenness": 0.0,
                "contrast": 0.0,
                "paper": 0.0,
                "noise": 0.0,
                "total": 0.0,
            }
        gray = analysis.gray
        field = analysis.field
        paper_mask = analysis.paper_mask

        values = gray[paper_mask]
        paper = float(np.percentile(values, 95))
        ink = float(np.percentile(values, 2))
        span = max(paper - ink, 0.0)

        ink_present = bool((values < paper - 20.0).mean() > 0.002)
        contrast = 0.0
        if ink_present:
            contrast = max(0.0, (float(cfg["min_contrast_span"]) - span) / 255.0)

        paper_deficit = max(0.0, (float(cfg["paper_target"]) - paper) / 255.0)

        field_values = field[paper_mask]
        mean_field = max(float(field_values.mean()), 1.0)
        unevenness = float(field_values.std() / mean_field)

        sigma = float(cfg["noise_sigma"])
        smooth = cv2.GaussianBlur(gray, (0, 0), sigma)
        residual = gray - smooth
        paper_pixels = paper_mask & (gray > paper * 0.85)
        if paper_pixels.any():
            noise = float(1.4826 * np.median(np.abs(residual[paper_pixels])) / 255.0)
        else:
            noise = 0.0

        total = unevenness + contrast + paper_deficit + noise
        return {
            "applicable": True,
            "unevenness": float(unevenness),
            "contrast": float(contrast),
            "paper": float(paper_deficit),
            "noise": float(noise),
            "total": float(total),
        }


class ContentPenaltyMeasure:
    """Content-preservation penalty of a candidate relative to the current page.

    Penalizes erased faint ink, flattened photo regions, introduced color cast
    and lost local structure. Returns a non-negative scalar (0 = preserved).
    """

    @staticmethod
    def _pearson(a, b):
        a = a.astype(np.float64).ravel()
        b = b.astype(np.float64).ravel()
        a = a - a.mean()
        b = b - b.mean()
        denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
        if denom <= 1e-12:
            return 1.0
        return float((a * b).sum() / denom)

    @staticmethod
    def _chroma(smooth, content_mask) -> np.ndarray:
        r = smooth[..., 0][content_mask]
        g = smooth[..., 1][content_mask]
        b = smooth[..., 2][content_mask]
        lum = max(float((0.299 * r + 0.587 * g + 0.114 * b).mean()), 1.0)
        return np.array([float((r - g).mean()) / lum, float((b - g).mean()) / lum])

    def penalty(self, before_rgb, after_rgb, region_mask=None, config=None) -> float:
        cfg = PhotometricSettings.merged(config)
        before = PagePhotometricAnalysis.of(before_rgb, region_mask, cfg)
        if before is None:
            return 0.0
        after = PagePhotometricAnalysis.of(after_rgb, before.region_mask, cfg)
        if after is None:
            return 1.0

        region = before.region_mask
        gray_b = before.gray
        gray_a = after.gray
        field_b = before.field
        field_a = after.field
        photo_mask = before.photo_mask
        paper_mask = before.paper_mask

        penalty = 0.0

        # 1. Ink retention: ink pixels (dark relative to local paper level) must
        # not be erased or washed out.
        ink_mask = paper_mask & (gray_b < field_b * 0.8)
        if ink_mask.any():
            darkness_b = (field_b[ink_mask] - gray_b[ink_mask]) / np.maximum(
                field_b[ink_mask], 1.0
            )
            darkness_a = np.clip(
                (field_a[ink_mask] - gray_a[ink_mask])
                / np.maximum(field_a[ink_mask], 1.0),
                0.0,
                None,
            )
            mean_b = max(float(darkness_b.mean()), 1e-6)
            ratio = float(darkness_a.mean()) / mean_b
            retention = float((darkness_a >= 0.5 * darkness_b).mean())
            limit = float(cfg["content_ink_retention"])
            ratio_floor = float(cfg["content_ink_ratio_floor"])
            penalty += max(
                max(0.0, 1.0 - ratio / ratio_floor),
                max(0.0, (limit - retention) / limit),
            )

        # 2. Photo preservation: normalized continuous-tone contrast must not
        # collapse (flattening photos).
        if photo_mask.any():
            norm_b = gray_b[photo_mask] / np.maximum(field_b[photo_mask], 1.0)
            norm_a = gray_a[photo_mask] / np.maximum(field_a[photo_mask], 1.0)
            std_b = float(norm_b.std())
            std_a = float(norm_a.std())
            if std_b > 1e-6:
                ratio = std_a / std_b
                limit = float(cfg["content_photo_contrast_ratio"])
                penalty += max(0.0, 1.0 - ratio / limit)

        # 3. Color cast: scale-invariant mean chroma of colored content pixels
        # (not neutral ink) must not shift noticeably. Chroma is measured on
        # lightly smoothed images so pixel noise does not read as color.
        before_rgb = before.rgb
        after_rgb = after.rgb
        smooth_b = cv2.GaussianBlur(before_rgb.astype(np.float32), (0, 0), 1.5)
        smooth_a = cv2.GaussianBlur(after_rgb.astype(np.float32), (0, 0), 1.5)
        channel_max = smooth_b.max(axis=2)
        channel_min = smooth_b.min(axis=2)
        saturation = channel_max - channel_min
        content_mask = (
            region
            & (gray_b < field_b * 0.85)
            & (saturation > float(cfg["content_color_saturation"]))
            & (gray_b > float(cfg["content_color_min_luminance"]))
        )
        if content_mask.sum() > 0.001 * region.sum():
            shift = float(
                np.linalg.norm(
                    self._chroma(smooth_a, content_mask)
                    - self._chroma(smooth_b, content_mask)
                )
            )
            limit = float(cfg["content_color_cast_limit"])
            penalty += max(0.0, (shift - limit) / limit)

        # 4. Structure: local detail must survive; erasing or blurring content
        # destroys it. Detail is illumination- and contrast-invariant.
        detail_b = cv2.GaussianBlur(gray_b, (0, 0), 2.0) - cv2.GaussianBlur(
            gray_b, (0, 0), 8.0
        )
        detail_a = cv2.GaussianBlur(gray_a, (0, 0), 2.0) - cv2.GaussianBlur(
            gray_a, (0, 0), 8.0
        )
        corr = self._pearson(detail_b[region], detail_a[region])
        limit = float(cfg["content_structure_corr"])
        penalty += max(0.0, (limit - corr) / limit)

        return float(penalty)


# ---------------------------------------------------------------------------
# Photometric operators (applied by the renderer from plan ops)
# ---------------------------------------------------------------------------


class RegionMaskedComposite:
    """Composite processed pixels inside the page region, keeping the canvas."""

    @staticmethod
    def apply_inside_mask(original, processed, region_mask):
        out = np.where(region_mask[..., None], processed, original)
        return np.clip(np.round(out), 0, 255).astype(np.uint8)


class IlluminationFlattenOp:
    """Flatten the estimated paper illumination field."""

    def apply(self, rgb, region_mask, params, cfg):
        field = IlluminationFieldEstimator().estimate(rgb, region_mask, cfg)
        if field is None:
            return rgb
        target = float(params.get("target_level", 255.0))
        scale = target / field
        out = rgb.astype(np.float32) * scale[..., None]
        return RegionMaskedComposite.apply_inside_mask(rgb, out, region_mask)


class ContrastStretchOp:
    """Stretch paper-region contrast after illumination normalisation."""

    def apply(self, rgb, region_mask, params, cfg):
        field = IlluminationFieldEstimator().estimate(rgb, region_mask, cfg)
        if field is None:
            return rgb
        gray = PhotometricSettings.luminance(rgb)
        photo_mask = PhotoRegionDetector().detect(gray, region_mask, field, cfg)
        paper_mask = region_mask & ~photo_mask
        if not paper_mask.any():
            paper_mask = region_mask
        normalized = gray / field * 255.0
        values = normalized[paper_mask]
        low_pct = float(params.get("low_percentile", cfg["contrast_low_percentile"]))
        high_pct = float(params.get("high_percentile", cfg["contrast_high_percentile"]))
        lo = float(np.percentile(values, low_pct))
        hi = float(np.percentile(values, high_pct))
        if hi - lo < 1.0:
            return rgb
        norm_rgb = rgb.astype(np.float32) / field[..., None] * 255.0
        stretched = (norm_rgb - lo) * (255.0 / (hi - lo))
        out = stretched * (field[..., None] / 255.0)
        return RegionMaskedComposite.apply_inside_mask(rgb, out, region_mask)


class DenoiseOp:
    """Edge-preserving bilateral denoise inside the page region."""

    def apply(self, rgb, region_mask, params, cfg):
        diameter = int(params.get("diameter", cfg["denoise_diameter"]))
        if diameter < 1:
            return rgb
        filtered = cv2.bilateralFilter(
            np.ascontiguousarray(rgb),
            diameter,
            float(params.get("sigma_color", cfg["denoise_sigma_color"])),
            float(params.get("sigma_space", cfg["denoise_sigma_space"])),
        )
        return RegionMaskedComposite.apply_inside_mask(
            rgb, filtered.astype(np.float32), region_mask
        )


class PhotometricOpRenderer:
    """Apply one plan photometric op to an RGB page image."""

    def __init__(self):
        self._handlers = {
            "illumination_flatten": IlluminationFlattenOp(),
            "contrast_stretch": ContrastStretchOp(),
            "denoise": DenoiseOp(),
        }

    def apply(self, rgb, op: PhotometricOp, config=None):
        cfg = PhotometricSettings.merged(config)
        handler = self._handlers.get(op.kind)
        if handler is None:
            raise NotImplementedError(f"photometric op {op.kind!r} not implemented")
        region_mask = PageRegionMask.of(rgb, cfg)
        return handler.apply(
            np.asarray(rgb, dtype=np.uint8), region_mask, op.params_dict(), cfg
        )


class PhotometricOps:
    """Factories for the photometric plan operations."""

    @staticmethod
    def illumination_flatten(target_level=255.0) -> PhotometricOp:
        return PhotometricOp(
            kind="illumination_flatten",
            params=(("target_level", float(target_level)),),
        )

    @staticmethod
    def contrast_stretch(low_percentile=None, high_percentile=None) -> PhotometricOp:
        params = []
        if low_percentile is not None:
            params.append(("low_percentile", float(low_percentile)))
        if high_percentile is not None:
            params.append(("high_percentile", float(high_percentile)))
        return PhotometricOp(kind="contrast_stretch", params=tuple(params))

    @staticmethod
    def denoise(diameter=5) -> PhotometricOp:
        return PhotometricOp(kind="denoise", params=(("diameter", int(diameter)),))
