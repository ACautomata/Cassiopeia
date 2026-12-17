"""Photometric processing (T9).

Pure image processing, no PDF I/O. Works on RGB uint8 numpy arrays and
returns a :class:`PhotometricResult` describing which output representation
the PDF writer should emit:

* ``color``: processed RGB page (Flate, or JPEG when ``jpeg_quality`` given).
* ``g4``: monochrome text-only page as a 1-bit image (ink 0, paper 255).
* ``mrc``: mixed-content monochrome page as Mixed Raster Content - a
  grayscale base image (photo regions preserved, text-region background
  white) plus a 1-bit foreground stencil for the binarized text ink.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage


@dataclass
class PhotometricResult:
    color_type: str  # "monochrome" | "color"
    mode: str  # "color" | "g4" | "mrc"
    flags: list[str]
    stats: dict
    rgb: np.ndarray | None = None  # mode == "color"
    gray: np.ndarray | None = None  # mode == "mrc": 8-bit grayscale base
    bits: np.ndarray | None = None  # mode g4/mrc: 0 = ink (black), 255 = paper
    jpeg_bytes: bytes | None = None
    jpeg_quality: int | None = None


class ColorTypeDetector:
    """Classifies a page as ``monochrome`` or ``color`` from HSV saturation."""

    @classmethod
    def detect(cls, rgb: np.ndarray, cfg: dict) -> tuple[str, dict]:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        sat = hsv[:, :, 1].astype(np.float32)
        pixel_thr = float(cfg.get("color_saturation_pixel_threshold", 40))
        mean_thr = float(cfg.get("color_saturation_mean_threshold", 20.0))
        frac_thr = float(cfg.get("color_saturation_fraction_threshold", 0.02))
        stats = {
            "saturation_mean": float(sat.mean()),
            "saturation_p95": float(np.percentile(sat, 95)),
            "saturation_fraction_above_threshold": float((sat > pixel_thr).mean()),
        }
        is_color = (
            stats["saturation_mean"] >= mean_thr
            or stats["saturation_fraction_above_threshold"] >= frac_thr
        )
        return ("color" if is_color else "monochrome"), stats


class MonochromePageProcessor:
    """Segments image regions and binarizes monochrome pages into G4/MRC layers."""

    @classmethod
    def process(cls, rgb: np.ndarray, cfg: dict) -> PhotometricResult:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        image_mask = cls._segment_image_region(gray, cfg)
        image_fraction = float(image_mask.mean())
        block_size, c_val = cls._adaptive_threshold_params(gray, cfg)
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            c_val,
        )
        stats = {
            "image_region_fraction": image_fraction,
            "adaptive_threshold_block_size": block_size,
            "adaptive_threshold_c": c_val,
        }
        if not image_mask.any():
            stats["binarized_fraction"] = 1.0
            return PhotometricResult(
                color_type="monochrome",
                mode="g4",
                flags=["binarized", "g4"],
                stats=stats,
                bits=binary,
            )

        # MRC: grayscale base keeps the photo regions and whites out the text
        # background; the G4 stencil carries the binarized text ink.
        base = np.where(image_mask, gray, np.uint8(255)).astype(np.uint8)
        stencil = np.where(image_mask, np.uint8(255), binary).astype(np.uint8)
        stats["binarized_fraction"] = float((~image_mask).mean())
        return PhotometricResult(
            color_type="monochrome",
            mode="mrc",
            flags=["binarized", "mrc", "g4"],
            stats=stats,
            gray=base,
            bits=stencil,
        )

    @classmethod
    def _segment_image_region(cls, gray: np.ndarray, cfg: dict) -> np.ndarray:
        """Boolean mask of halftone/continuous-tone image regions.

        Blocks are classified from their paper fraction and tonal variation:
        image blocks are mostly non-paper, have tonal variation (not flat), and
        are not high-contrast bimodal text/ink blocks. Candidate blocks are
        filled and grown by a few neighbouring blocks (photo boundary blocks
        mix image and paper), small speckles are dropped, the mask is upsampled
        and trimmed to non-paper pixels so paper stays on the text side.
        """
        h, w = gray.shape
        block = max(4, int(cfg.get("region_block_size", 16)))
        gh = (h + block - 1) // block
        gw = (w + block - 1) // block
        pad_h, pad_w = gh * block - h, gw * block - w
        padded = cv2.copyMakeBorder(gray, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
        blocks = (
            padded.astype(np.float32)
            .reshape(gh, block, gw, block)
            .transpose(0, 2, 1, 3)
            .reshape(gh, gw, block * block)
        )

        ink = float(np.percentile(gray, 5))
        paper = float(np.percentile(gray, 95))
        span = max(paper - ink, 1.0)
        paper_margin = max(
            2.0, float(cfg.get("region_paper_margin_frac", 0.02)) * span
        )
        paper_cut = paper - paper_margin

        paper_fraction = (blocks >= paper_cut).mean(axis=2)
        nonpaper = 1.0 - paper_fraction
        std = blocks.std(axis=2)
        value_range = blocks.max(axis=2) - blocks.min(axis=2)

        # Uniform canvas/background blocks (same level as the image corners) are
        # never image content, even when dark.
        patch = max(1, int(cfg.get("region_corner_patch", 4)))
        corners = np.concatenate(
            [
                gray[:patch, :patch].ravel(),
                gray[:patch, -patch:].ravel(),
                gray[-patch:, :patch].ravel(),
                gray[-patch:, -patch:].ravel(),
            ]
        ).astype(np.float32)
        bg_level = float(np.median(corners))
        bg_tol = float(cfg.get("region_background_tolerance", 2.0))
        bg_like = (std < 1.0) & (np.abs(blocks.mean(axis=2) - bg_level) < bg_tol)

        candidate = (
            (nonpaper >= float(cfg.get("region_min_nonpaper_fraction", 0.7)))
            & (paper_fraction <= float(cfg.get("region_max_paper_fraction", 0.1)))
            & (std >= float(cfg.get("region_min_std", 1.0)))
            & (std <= float(cfg.get("region_max_std", 60.0)))
            & (value_range <= float(cfg.get("region_max_range", 140.0)))
        )

        mask = ndimage.binary_fill_holes(candidate)

        grow_ok = (
            (paper_fraction <= float(cfg.get("region_grow_max_paper_fraction", 0.85)))
            & (nonpaper >= float(cfg.get("region_grow_min_nonpaper_fraction", 0.15)))
            & ~bg_like
        )
        kernel3 = np.ones((3, 3), np.uint8)
        for _ in range(int(cfg.get("region_grow_iterations", 3))):
            grown = (
                cv2.dilate(mask.astype(np.uint8), kernel3).astype(bool)
                & grow_ok
                & ~mask
            )
            if not grown.any():
                break
            mask = mask | grown
        mask = ndimage.binary_fill_holes(mask)

        num, labels, comp_stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        min_area_px = float(cfg.get("region_min_area_frac", 0.02)) * h * w
        kept = np.zeros_like(mask)
        for label in range(1, num):
            area_px = comp_stats[label, cv2.CC_STAT_AREA] * block * block
            if area_px >= min_area_px:
                kept[labels == label] = 1

        full = np.kron(kept.astype(np.uint8), np.ones((block, block), np.uint8))[:h, :w]
        full = np.logical_and(full.astype(bool), gray.astype(np.float32) < paper_cut)
        dilate_px = int(cfg.get("region_dilate_px", 2))
        if dilate_px > 0 and full.any():
            k = 2 * dilate_px + 1
            full = cv2.dilate(full.astype(np.uint8), np.ones((k, k), np.uint8)).astype(
                bool
            )
            full = np.logical_and(full, gray.astype(np.float32) < paper_cut)
        return full

    @classmethod
    def _adaptive_threshold_params(cls, gray: np.ndarray, cfg: dict) -> tuple[int, float]:
        h, w = gray.shape
        block_size = int(cfg.get("adaptive_threshold_block_size", 31))
        if block_size % 2 == 0:
            block_size += 1
        max_block = min(h, w)
        if max_block % 2 == 0:
            max_block -= 1
        block_size = max(3, min(block_size, max_block))
        return block_size, float(cfg.get("adaptive_threshold_c", 10.0))


class ColorPageProcessor:
    """Flattens background, stretches contrast, suppresses show-through and demoires."""

    @classmethod
    def process(
        cls, rgb: np.ndarray, cfg: dict, *, demoire: bool, jpeg_quality: int | None
    ) -> PhotometricResult:
        work = rgb.astype(np.float32)
        lum_before = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        paper_before = float(np.percentile(lum_before, 95))

        bg, bg_est = cls._flatten_background(work, cfg)
        flat = np.clip(work / bg * 255.0, 0.0, 255.0)

        lum = cls._luminance(flat)
        low_pct = float(cfg.get("contrast_low_percentile", 0.5))
        high_pct = float(cfg.get("contrast_high_percentile", 99.5))
        lo = float(np.percentile(lum, low_pct))
        hi = float(np.percentile(lum, high_pct))
        if hi - lo < 1.0:
            hi = lo + 1.0
        stretched = np.clip((flat - lo) * (255.0 / (hi - lo)), 0.0, 255.0)
        enhanced = cls._suppress_showthrough(stretched, cfg)

        flags: list[str] = []
        demo_peaks = 0
        if demoire:
            enhanced, demo_peaks = cls._demoire(enhanced, cfg)
            flags.append("demoire_applied")

        out8 = np.clip(np.round(enhanced), 0, 255).astype(np.uint8)
        denoise = bool(cfg.get("denoise", True))
        if denoise:
            ksize = int(cfg.get("denoise_median_ksize", 3))
            if ksize >= 3:
                if ksize % 2 == 0:
                    ksize += 1
                out8 = cv2.medianBlur(np.ascontiguousarray(out8), ksize)

        jpeg_bytes = None
        if jpeg_quality is not None:
            ok, encoded = cv2.imencode(
                ".jpg",
                out8[:, :, ::-1],
                [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
            )
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            jpeg_bytes = encoded.tobytes()
            flags.append("jpeg_encoded")

        lum_after = cv2.cvtColor(out8, cv2.COLOR_RGB2GRAY).astype(np.float32)
        stats = {
            "background_kernel": int(cfg.get("background_kernel", 41)),
            "background_mean_before": float(bg_est.mean()),
            "paper_level_before": paper_before,
            "paper_level_after": float(np.percentile(lum_after, 95)),
            "contrast_low": lo,
            "contrast_high": hi,
            "denoised": denoise,
            "demoire": bool(demoire),
            "demoire_notch_peaks": demo_peaks,
            "jpeg_quality": jpeg_quality,
        }
        return PhotometricResult(
            color_type="color",
            mode="color",
            flags=flags,
            stats=stats,
            rgb=out8,
            jpeg_bytes=jpeg_bytes,
            jpeg_quality=jpeg_quality,
        )

    @classmethod
    def _odd_kernel_size(cls, value: int, min_dim: int) -> int:
        k = max(3, int(value))
        if min_dim < k:
            k = max(3, min_dim if min_dim % 2 == 1 else min_dim - 1)
        if k % 2 == 0:
            k += 1
        return k

    @classmethod
    def _flatten_background(cls, work: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
        h, w = work.shape[:2]
        k = cls._odd_kernel_size(int(cfg.get("background_kernel", 41)), min(h, w))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bg = np.empty_like(work)
        for channel in range(3):
            closed = cv2.morphologyEx(work[:, :, channel], cv2.MORPH_CLOSE, kernel)
            bg[:, :, channel] = closed
        sigma = float(cfg.get("background_blur_sigma", 15.0))
        if sigma > 0:
            bg = cv2.GaussianBlur(bg, (0, 0), sigma)
        return np.maximum(bg, 1.0), bg

    @classmethod
    def _luminance(cls, img: np.ndarray) -> np.ndarray:
        return 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]

    @classmethod
    def _suppress_showthrough(cls, img: np.ndarray, cfg: dict) -> np.ndarray:
        """Mildly push near-white paper toward 255 to fade show-through ghosts."""
        strength = float(cfg.get("showthrough_strength", 0.6))
        start = float(cfg.get("showthrough_start", 0.80)) * 255.0
        if strength <= 0.0 or start >= 255.0:
            return img
        lum = cls._luminance(img)
        t = np.clip((lum - start) / max(255.0 - start, 1e-6), 0.0, 1.0)
        lift = (strength * t)[..., None]
        return img + (255.0 - img) * lift

    @classmethod
    def _demoire(cls, img: np.ndarray, cfg: dict) -> tuple[np.ndarray, int]:
        """Modest demoire: notch out dominant periodic peaks plus mild bilateral."""
        strength = float(cfg.get("demoire_strength", 1.0))
        if strength <= 0.0:
            return img, 0
        h, w = img.shape[:2]
        lum = cls._luminance(img).astype(np.float32)
        mean_level = float(lum.mean())
        spectrum = np.fft.fftshift(np.fft.fft2(lum - mean_level))
        magnitude = np.abs(spectrum)

        cy, cx = h // 2, w // 2
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        radius = np.hypot(yy - cy, xx - cx)
        low_cut = max(3.0, min(h, w) * float(cfg.get("demoire_low_freq_frac", 0.08)))
        magnitude = np.where(radius >= low_cut, magnitude, 0.0)

        count = int(cfg.get("demoire_notch_count", 4))
        sigma = max(1.5, min(h, w) * float(cfg.get("demoire_notch_sigma_frac", 0.01)))
        notch = np.ones((h, w), dtype=np.float32)
        peaks = 0
        for _ in range(count):
            idx = int(np.argmax(magnitude))
            py, px = divmod(idx, w)
            if magnitude[py, px] <= 0.0:
                break
            peaks += 1
            for qy, qx in ((py, px), ((2 * cy - py) % h, (2 * cx - px) % w)):
                dist2 = (yy - qy) ** 2 + (xx - qx) ** 2
                notch *= 1.0 - strength * np.exp(-dist2 / (2.0 * sigma * sigma))
                # Do not re-pick the same peak (or its immediate lobes).
                magnitude[(dist2 <= (3.0 * sigma) ** 2) | (radius < low_cut)] = 0.0

        filtered = np.real(
            np.fft.ifft2(np.fft.ifftshift(spectrum * notch))
        ).astype(np.float32)
        delta = (filtered + mean_level - lum)[..., None]
        out = np.clip(img + delta, 0.0, 255.0)
        out8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
        d = int(cfg.get("demoire_bilateral_d", 3))
        if d > 0:
            out8 = cv2.bilateralFilter(
                np.ascontiguousarray(out8),
                d,
                float(cfg.get("demoire_bilateral_sigma_color", 25.0)),
                float(cfg.get("demoire_bilateral_sigma_space", 3.0)),
            )
        return out8.astype(np.float32), peaks


class PhotometricProcessor:
    """Runs the photometric stage on an RGB page image."""

    @classmethod
    def process(
        cls,
        rgb: np.ndarray,
        cfg: dict | None = None,
        *,
        demoire: bool = False,
        jpeg_quality: int | None = None,
    ) -> PhotometricResult:
        """Run the photometric stage on an RGB page image."""
        cfg = cfg or {}
        if jpeg_quality is not None and not 1 <= int(jpeg_quality) <= 100:
            raise ValueError(f"JPEG quality must be in 1..100, got {jpeg_quality}")
        color_type, sat_stats = ColorTypeDetector.detect(rgb, cfg)
        if color_type == "color":
            result = ColorPageProcessor.process(
                rgb, cfg, demoire=demoire, jpeg_quality=jpeg_quality
            )
        else:
            result = MonochromePageProcessor.process(rgb, cfg)
        result.stats = {**sat_stats, "color_type": color_type, **result.stats}
        return result
