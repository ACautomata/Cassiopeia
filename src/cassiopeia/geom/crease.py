"""Crease detection, splitting and block rectification (T8).

Dual-evidence crease detection
------------------------------
A page is a **creased page** only when two independent pieces of evidence
agree:

1. *In-page ridge* (primary): a near-vertical dark or bright line running
   inside the page, found from the column intensity profile (column average
   over the page interior, smoothed) plus a ridge-profile confirmation (the
   column is a local intensity extremum against shoulders on both sides over a
   half-width window) and per-band vertical support.  Coordinates are the
   image continuous pixel frame (pixel ``(c, r)`` centre is ``(c + 0.5,
   r + 0.5)``); the line is reported as a point + direction and as the column
   ``x_at_mid`` at the page mid-height.

2. *Text-line curvature sign change* (confirmation): the detected text lines
   are split at the ridge line and the baseline curvature on the left and on
   the right of the ridge must have opposite signs with a significant
   magnitude on both sides.  All text lines are fitted jointly with the
   vertical-ruling developable baseline model ``y_l(x) = a_l + b_l x + k_l *
   (alpha x^2)`` per side, where ``k_l`` is the line's normalised vertical
   offset from the page centre; pooling the lines makes the per-side curvature
   sign robust despite sub-pixel text-line sag.

Both evidences are required: a gutter-shadow dark band on a smoothly curved
page produces a ridge but no curvature sign change (rejected); opposite
curvature signs without an in-page ridge are also rejected.

Splitting and block rectification
---------------------------------
The page is split along the crease column into a left and a right block.  Each
block re-enters the classifier on its cropped raster and is rectified by its
own branch.  For a vertical-ruling piece (the synth crease pieces are
circular-arc developable pieces), the cross-section is recovered from the
page's top/bottom boundary height profile ``h(x)`` with the intrinsic frame
anchored at the page's x-centre (``X = (x - x_center) * H_out / h(x)``) and the
depth scale solved so that the total flat arc length equals the output page
width.  The flat arc-length coordinate ``u`` is split at the image position of
the crease column; the left block is resampled to output columns ``[0,
w_left)`` and the right block to ``[w_left, W_out)``, both sharing the same
vertical frame, and the two block rasters are stitched.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from cassiopeia.geom.models import (
    GeneralModel,
    GeneralModelBuilder,
    SurfaceModelSettings,
)
from cassiopeia.geom.unroll import UnrollInterpolation
from cassiopeia.geom.utils import DarkCanvasThresholds, RgbImage

CREASE_DEFAULTS = {
    "ridge_smooth_sigma": 1.0,
    "ridge_profile_half_width_px": 9,
    "ridge_edge_margin_frac": 0.06,
    "ridge_min_strength": 0.15,
    "ridge_min_contrast": 20.0,
    "ridge_band_count": 5,
    "ridge_min_band_support": 0.6,
    "ridge_band_peak_ratio": 0.5,
    "ridge_band_search_px": 8.0,
    "ridge_line_max_slope": 0.25,
    "curvature_point_margin_px": 1.5,
    "curvature_min_side_points": 6,
    "curvature_min_lines": 3,
    "curvature_point_outlier_px": 2.5,
    "curvature_sign_change_min_magnitude": 0.005,
    "block_min_area_fraction": 0.05,
    "splitting_min_width_fraction": 0.12,
    "block_curvature_min": 0.012,
    "crease_line_tolerance_px": 4.0,
    "truth_deviation_tolerance": 0.002,
}


class CreaseSettings:
    """Merged ``[crease]`` configuration with built-in defaults."""

    @classmethod
    def from_config(cls, cfg=None) -> dict:
        """Merged ``[crease]`` configuration (falls back to built-in defaults)."""
        merged = dict(CREASE_DEFAULTS)
        if isinstance(cfg, dict):
            section = cfg.get("crease")
            if isinstance(section, dict):
                merged.update(section)
        return merged


# ---------------------------------------------------------------------------
# Page mask and column profile
# ---------------------------------------------------------------------------


class PageInteriorMask:
    """Boolean page-interior mask (dark canvas foreground, else full frame)."""

    @classmethod
    def detect(cls, rgb: np.ndarray, cfg: dict) -> tuple[np.ndarray, bool]:
        """Boolean page-interior mask (dark canvas foreground, else full frame)."""
        height, width = rgb.shape[:2]
        border = np.concatenate(
            [rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0
        ).astype(np.float32)
        bg = np.median(border, axis=0)
        dark_cfg = DarkCanvasThresholds.from_config(cfg)
        bg_tol = float(dark_cfg["dark_canvas_background_tolerance"])
        near_bg = (
            np.abs(border - bg[None, :]).max(axis=1) < bg_tol
        ).mean()
        dark_canvas = (
            float(bg.mean()) < float(dark_cfg["dark_canvas_max_mean"])
            and float(near_bg) > float(dark_cfg["dark_canvas_border_uniformity_min"])
        )
        if not dark_canvas:
            return np.ones((height, width), dtype=bool), False
        cue_cfg = (cfg.get("cues") if isinstance(cfg, dict) else None) or {}
        bg_diff = float(cue_cfg.get("ink_background_diff", 40.0))
        diff = np.abs(
            rgb.astype(np.int16) - bg[None, None, :].astype(np.int16)
        ).max(axis=2)
        foreground = (diff > bg_diff).astype(np.uint8) * 255
        foreground = cv2.morphologyEx(
            foreground, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8)
        )
        contours, _ = cv2.findContours(
            foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if not contours:
            return np.ones((height, width), dtype=bool), False
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area < 0.15 * width * height:
            return np.ones((height, width), dtype=bool), False
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
        return mask > 0, True


class ColumnIntensityProfile:
    """Mean gray intensity per column over the masked page rows."""

    def __init__(self, values: np.ndarray, valid: np.ndarray):
        self.values = values
        self.valid = valid

    @classmethod
    def measure(cls, gray, erode_mask, rows_sel=None) -> "ColumnIntensityProfile":
        """Mean gray per column over masked rows; NaN where no rows contribute."""
        mask = erode_mask
        if rows_sel is not None:
            mask = mask & rows_sel[:, None]
        count = mask.sum(axis=0)
        profile = np.full(gray.shape[1], np.nan, dtype=np.float32)
        valid = count > 0
        if valid.any():
            sums = (gray * mask).sum(axis=0)
            profile[valid] = sums[valid] / count[valid]
        return cls(profile, valid)

    def segment_smoothed(self, x0: int, x1: int, sigma: float) -> np.ndarray:
        """Fill gaps and smooth the profile segment ``[x0, x1]``."""
        p = np.asarray(self.values[x0 : x1 + 1], dtype=np.float32).copy()
        nan = ~np.isfinite(p)
        if nan.any():
            good = ~nan
            if not good.any():
                return p
            p[nan] = np.interp(np.nonzero(nan)[0], np.nonzero(good)[0], p[good])
        if sigma and sigma > 0:
            p = cv2.GaussianBlur(p.reshape(1, -1), (0, 0), float(sigma)).ravel()
        return p


class RidgeResponse:
    """Signed ridge response of a column intensity profile."""

    def __init__(self, profile, half_width, polarity):
        self.profile = np.asarray(profile, dtype=np.float32)
        self.half_width = int(half_width)
        self.polarity = float(polarity)
        self.values = self._compute()

    def _compute(self) -> np.ndarray:
        """Signed ridge response: positive where the profile is a local extremum.

        ``polarity`` is ``+1`` for a dark ridge (local minimum) and ``-1`` for a
        bright ridge (local maximum).  Returns an array with -inf where the
        extremum condition fails.
        """
        p = self.profile
        n = len(p)
        resp = np.full(n, -np.inf, dtype=np.float32)
        if n <= 2 * self.half_width + 1:
            return resp
        d = self.half_width
        for i in range(d, n - d):
            left = float(p[i - d])
            right = float(p[i + d])
            shoulder = 0.5 * (left + right)
            signed = self.polarity * (shoulder - float(p[i]))
            if self.polarity > 0:
                ok = float(p[i]) <= left and float(p[i]) <= right
            else:
                ok = float(p[i]) >= left and float(p[i]) >= right
            if ok and signed > 0:
                resp[i] = signed
        return resp

    @classmethod
    def refine_peak(cls, response, index: int, half_width, x_offset: float) -> float:
        """Sub-pixel peak position from a weighted centroid around ``index``."""
        n = len(response)
        d = int(half_width)
        lo = max(d, index - d // 2)
        hi = min(n - d, index + d // 2 + 1)
        wts = np.clip(response[lo:hi], 0.0, None)
        xs = np.arange(lo, hi, dtype=float) + float(x_offset)
        if float(wts.sum()) <= 0.0:
            return float(index + x_offset)
        return float((wts * xs).sum() / wts.sum())


class RidgeDetector:
    """Detects the strongest near-vertical in-page intensity ridge."""

    def __init__(self, cfg=None):
        self.config = cfg
        self.settings = CreaseSettings.from_config(cfg)

    def detect(self, image) -> dict | None:
        """Detect the strongest near-vertical in-page intensity ridge.

        Returns a JSON-safe dict with ``point``, ``direction``, ``x_at_mid``,
        ``slope_dx_dy``, ``strength`` (relative shoulder contrast), ``contrast``
        (gray levels), ``polarity`` (``"dark"`` / ``"bright"``), ``support``
        (fraction of vertical bands confirming the ridge) and ``y_mid``; or
        ``None`` when no candidate line exists.
        """
        ccfg = self.settings
        rgb = RgbImage.coerce(image)
        height, width = rgb.shape[:2]
        if height < 16 or width < 16:
            return None
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        mask, _ = PageInteriorMask.detect(rgb, self.config)
        if not mask.any():
            return None
        erode_mask = cv2.erode(
            mask.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)
        ).astype(bool)
        if erode_mask.sum() < 64:
            erode_mask = mask

        profile = ColumnIntensityProfile.measure(gray, erode_mask)
        if int(profile.valid.sum()) < 20:
            return None
        cols = np.nonzero(profile.valid)[0]
        x0, x1 = int(cols[0]), int(cols[-1])
        if x1 - x0 < 20:
            return None
        seg = profile.segment_smoothed(x0, x1, float(ccfg["ridge_smooth_sigma"]))
        n = len(seg)
        d = max(2, int(round(float(ccfg["ridge_profile_half_width_px"]))))
        if n <= 2 * d + 4:
            return None
        margin = max(d + 1, int(round(float(ccfg["ridge_edge_margin_frac"]) * n)))
        resp_dark = RidgeResponse(seg, d, +1.0).values
        resp_bright = RidgeResponse(seg, d, -1.0).values
        dark_best = float(np.max(resp_dark)) if np.isfinite(resp_dark).any() else -np.inf
        bright_best = (
            float(np.max(resp_bright)) if np.isfinite(resp_bright).any() else -np.inf
        )
        if dark_best <= -np.inf and bright_best <= -np.inf:
            return None
        polarity = +1.0 if dark_best >= bright_best else -1.0
        resp = resp_dark if polarity > 0 else resp_bright
        # Exclude page edges from the candidate search.
        masked = resp.copy()
        masked[:margin] = -np.inf
        masked[n - margin :] = -np.inf
        if not np.isfinite(masked).any():
            return None
        i_best = int(np.argmax(masked))
        best = float(masked[i_best])
        if not math.isfinite(best) or best <= 0.0:
            return None
        x_ref = RidgeResponse.refine_peak(masked, i_best, d, x0 + 0.5)
        shoulder = 0.5 * (float(seg[i_best - d]) + float(seg[i_best + d]))
        strength = float(best / max(shoulder, 1.0))

        ys_idx = np.nonzero(mask.any(axis=1))[0]
        y_top_page = int(ys_idx[0])
        y_bot_page = int(ys_idx[-1])
        y_mid = 0.5 * (y_top_page + y_bot_page + 1)
        xs_page = np.nonzero(mask.any(axis=0))[0]
        page_x_left = float(xs_page[0])
        page_x_right = float(xs_page[-1] + 1)

        band_n = max(1, int(round(float(ccfg["ridge_band_count"]))))
        search = max(2, int(round(float(ccfg["ridge_band_search_px"]))))
        peak_ratio = float(ccfg["ridge_band_peak_ratio"])
        edges = np.linspace(y_top_page, y_bot_page + 1, band_n + 1)
        band_xs = []
        band_ys = []
        for b in range(band_n):
            row_sel = np.zeros(height, dtype=bool)
            row_sel[int(round(edges[b])) : int(round(edges[b + 1]))] = True
            if not row_sel.any():
                continue
            band_profile = ColumnIntensityProfile.measure(gray, erode_mask, row_sel)
            if int(band_profile.valid.sum()) < 20:
                continue
            band_seg = band_profile.segment_smoothed(
                x0, x1, float(ccfg["ridge_smooth_sigma"])
            )
            if len(band_seg) != n:
                continue
            band_resp = RidgeResponse(band_seg, d, polarity).values
            xi = int(round(x_ref - (x0 + 0.5)))
            lo = max(margin, xi - search)
            hi = min(n - margin, xi + search + 1)
            if lo >= hi:
                continue
            window = band_resp[lo:hi]
            if not np.isfinite(window).any():
                continue
            j = lo + int(np.argmax(window))
            if float(band_resp[j]) >= peak_ratio * best:
                bx = RidgeResponse.refine_peak(band_resp, j, d, x0 + 0.5)
                band_xs.append(bx)
                band_ys.append(0.5 * (edges[b] + edges[b + 1]))
        support = float(len(band_xs)) / float(band_n) if band_n > 0 else 1.0

        slope = 0.0
        orientation_ok = True
        x_at_mid = x_ref
        if len(band_xs) >= 3:
            try:
                coef = np.polyfit(
                    np.asarray(band_ys, float), np.asarray(band_xs, float), 1
                )
                fit_slope = float(coef[0])
            except (ValueError, np.linalg.LinAlgError):
                fit_slope = 0.0
            max_slope = float(ccfg["ridge_line_max_slope"])
            if abs(fit_slope) <= max_slope:
                slope = fit_slope
                x_at_mid = float(np.polyval(coef, y_mid))
            else:
                orientation_ok = False
        elif len(band_xs) == 0:
            orientation_ok = False

        direction = np.array([slope, 1.0], dtype=float)
        direction = direction / max(float(np.linalg.norm(direction)), 1e-9)
        return {
            "point": [float(x_at_mid), float(y_mid)],
            "direction": [float(direction[0]), float(direction[1])],
            "x_at_mid": float(x_at_mid),
            "slope_dx_dy": float(slope),
            "y_mid": float(y_mid),
            "strength": float(strength),
            "contrast": float(best),
            "shoulder": float(shoulder),
            "polarity": "dark" if polarity > 0 else "bright",
            "support": float(support),
            "orientation_ok": bool(orientation_ok),
            "strength_threshold": float(ccfg["ridge_min_strength"]),
            "profile": {
                "half_width_px": d,
                "smooth_sigma": float(ccfg["ridge_smooth_sigma"]),
                "page_x_range": [float(page_x_left), float(page_x_right)],
                "column_x": float(x_ref),
            },
        }


# ---------------------------------------------------------------------------
# Curvature sign change across the ridge line
# ---------------------------------------------------------------------------


class CurvatureSignChangeAnalyzer:
    """Evaluates text-line curvature on both sides of a ridge line."""

    def __init__(self, cfg=None):
        self.config = cfg
        self.settings = CreaseSettings.from_config(cfg)

    def sign_change(
        self, cues, ridge: dict | None, page_center_y: float, page_height: float
    ) -> dict:
        """Evaluate text-line curvature on both sides of a ridge line.

        ``ridge`` is the dict from :meth:`RidgeDetector.detect`.  The returned
        dict logs both signed side curvatures, their signs and the evidence
        verdict.
        """
        ccfg = self.settings
        empty = {
            "sign_change": False,
            "opposite_signs": False,
            "magnitude_ok": False,
            "curvature_left": 0.0,
            "curvature_right": 0.0,
            "sign_left": 0,
            "sign_right": 0,
            "alpha_left": 0.0,
            "alpha_right": 0.0,
            "magnitude_left": 0.0,
            "magnitude_right": 0.0,
            "lines_left": 0,
            "lines_right": 0,
            "points_left": 0,
            "points_right": 0,
            "threshold": float(ccfg["curvature_sign_change_min_magnitude"]),
        }
        if ridge is None or cues is None:
            return empty
        raw_lines = getattr(cues, "text_lines", None) or []
        if len(raw_lines) < int(ccfg["curvature_min_lines"]):
            return empty
        page_height = float(page_height) if page_height else 1.0
        if page_height <= 1e-6:
            page_height = 1.0
        lines = []
        for line in raw_lines:
            glyph = line.get("glyph_points")
            if not glyph:
                continue
            pts = np.asarray(glyph, dtype=float).reshape(-1, 2)
            if len(pts) < 4:
                continue
            mean_y = float(pts[:, 1].mean())
            k = (mean_y - float(page_center_y)) / page_height
            lines.append({"points": pts, "k": k, "y": mean_y})
        if len(lines) < int(ccfg["curvature_min_lines"]):
            return empty
        x_at_mid = float(ridge.get("x_at_mid", ridge["point"][0]))
        slope = float(ridge.get("slope_dx_dy", 0.0))
        y_mid = float(ridge.get("y_mid", ridge.get("point", [0.0, 0.0])[1]))
        left = self._fit_side_alpha(lines, x_at_mid, slope, y_mid, "left")
        right = self._fit_side_alpha(lines, x_at_mid, slope, y_mid, "right")
        out = dict(empty)
        if left is not None:
            alpha, rms, n_pts, n_lines, span, mean_k = left
            signed = 2.0 * mean_k * alpha * span
            out["alpha_left"] = float(alpha)
            out["curvature_left"] = float(signed)
            out["magnitude_left"] = float(abs(signed))
            out["sign_left"] = int(np.sign(alpha)) if abs(alpha) > 1e-12 else 0
            out["lines_left"] = int(n_lines)
            out["points_left"] = int(n_pts)
            out["rms_left"] = float(rms)
            out["span_left"] = float(span)
        if right is not None:
            alpha, rms, n_pts, n_lines, span, mean_k = right
            signed = 2.0 * mean_k * alpha * span
            out["alpha_right"] = float(alpha)
            out["curvature_right"] = float(signed)
            out["magnitude_right"] = float(abs(signed))
            out["sign_right"] = int(np.sign(alpha)) if abs(alpha) > 1e-12 else 0
            out["lines_right"] = int(n_lines)
            out["points_right"] = int(n_pts)
            out["rms_right"] = float(rms)
            out["span_right"] = float(span)
        threshold = float(ccfg["curvature_sign_change_min_magnitude"])
        out["opposite_signs"] = bool(
            out["sign_left"] * out["sign_right"] < 0
        )
        out["magnitude_ok"] = bool(left is not None and right is not None)
        out["sign_change"] = bool(
            out["opposite_signs"]
            and out["magnitude_left"] >= threshold
            and out["magnitude_right"] >= threshold
        )
        return out

    @staticmethod
    def _theil_sen_line(x, y):
        """Robust straight-line fit: median pairwise slope, median intercept."""
        n = len(x)
        slopes = []
        for i in range(n):
            for j in range(i + 1, n):
                dx = float(x[j] - x[i])
                if abs(dx) > 1e-9:
                    slopes.append(float(y[j] - y[i]) / dx)
        if not slopes:
            return 0.0, float(np.median(y))
        slope = float(np.median(slopes))
        return slope, float(np.median(y - slope * x))

    @classmethod
    def _clean_side_points(cls, sel, tol):
        """Reject stray glyph points far from a per-line robust straight fit.

        Glyph bottoms contain punctuation/descender outliers several pixels off the
        text baseline; leaving them in lets the joint curvature fit flip sign on
        the shorter side of a crease.
        """
        if len(sel) < 4:
            return sel
        x = sel[:, 0]
        y = sel[:, 1]
        slope, intercept = cls._theil_sen_line(x, y)
        resid = y - (slope * x + intercept)
        keep = np.abs(resid) <= tol
        if int(keep.sum()) < max(3, len(sel) // 2):
            return sel
        return sel[keep]

    def _fit_side_alpha(self, lines, x_at_mid, slope, y_mid, side):
        """Robust joint fit of the shared side curvature coefficient ``alpha``.

        Every horizontal text line ``l`` with normalised vertical offset ``k_l``
        shares one perspective cross-section profile
        ``h(t) = beta1 * t + alpha * t^2`` (``t = x - x_at_mid``):
        ``y = a_l + k_l * (beta1 * t + alpha * t^2)``.  Sharing the shape terms
        keeps the fit well conditioned on the shorter side of a crease, where
        per-line linear terms would otherwise absorb real curvature.  Stray glyph
        points are rejected with a per-line robust straight fit before the joint
        IRLS solve.  Returns ``(alpha, rms, n_points, n_lines, span, mean_k)`` or
        ``None``.
        """
        ccfg = self.settings
        margin = float(ccfg["curvature_point_margin_px"])
        outlier_tol = float(ccfg["curvature_point_outlier_px"])
        rows = []
        ys = []
        line_ids = []
        span_by_line = {}
        ks = []
        for li, line in enumerate(lines):
            k = float(line.get("k", 0.0))
            if abs(k) < 1e-6:
                continue
            pts = np.asarray(
                line.get("points", line.get("glyph_points", [])), dtype=float
            )
            if pts.ndim != 2 or len(pts) == 0:
                continue
            x_line = x_at_mid + slope * (pts[:, 1] - y_mid)
            if side == "left":
                sel = pts[pts[:, 0] < x_line - margin]
            else:
                sel = pts[pts[:, 0] > x_line + margin]
            if len(sel) < 2:
                continue
            if float(sel[:, 0].max() - sel[:, 0].min()) < 1.0:
                continue
            sel = self._clean_side_points(sel, outlier_tol)
            span_by_line[li] = float(sel[:, 0].max() - sel[:, 0].min())
            ks.append(abs(k))
            for x, y in sel:
                t = float(x) - x_at_mid
                rows.append((k * t, k * t * t))
                ys.append(float(y))
                line_ids.append(li)
        if len(rows) < int(ccfg["curvature_min_side_points"]):
            return None
        uniq = sorted(set(line_ids))
        if len(uniq) < int(ccfg["curvature_min_lines"]):
            return None
        idx_map = {li: j for j, li in enumerate(uniq)}
        y_vec = np.asarray(ys, dtype=float)
        A = np.zeros((len(rows), 2 + len(uniq)), dtype=float)
        for i, ((linear, quad), li) in enumerate(zip(rows, line_ids)):
            A[i, 0] = linear
            A[i, 1] = quad
            A[i, 2 + idx_map[li]] = 1.0
        weights = np.ones(len(y_vec), dtype=float)
        coef = np.zeros(A.shape[1], dtype=float)
        for _ in range(5):
            Aw = A * weights[:, None]
            try:
                coef, *_ = np.linalg.lstsq(Aw, y_vec * weights, rcond=None)
            except np.linalg.LinAlgError:
                return None
            resid = y_vec - A @ coef
            med = float(np.median(resid))
            mad = float(np.median(np.abs(resid - med))) + 1e-6
            scale = max(1.4826 * mad, 0.25)
            weights = 1.0 / np.sqrt(1.0 + (resid / (2.0 * scale)) ** 2)
        resid = y_vec - A @ coef
        rms = float(np.sqrt(np.mean(resid ** 2)))
        alpha = float(coef[1])
        span = float(np.mean([span_by_line[li] for li in uniq]))
        mean_k = float(np.mean(ks))
        return alpha, rms, int(len(y_vec)), int(len(uniq)), span, mean_k


# ---------------------------------------------------------------------------
# Combined dual-evidence detector
# ---------------------------------------------------------------------------


class CreaseEvidenceDetector:
    """Runs both crease evidences on one page and returns a JSON-safe dict."""

    def __init__(self, cfg=None):
        self.config = cfg
        self.settings = CreaseSettings.from_config(cfg)

    def detect(self, image, cues) -> dict:
        """Run both crease evidences on one page and return a JSON-safe dict."""
        ccfg = self.settings
        rgb = RgbImage.coerce(image)
        mask, _ = PageInteriorMask.detect(rgb, self.config)
        ys, _ = np.nonzero(mask)
        if len(ys):
            page_center_y = float(ys.mean())
            page_height = float(ys.max() - ys.min() + 1)
        else:
            page_center_y = rgb.shape[0] / 2.0
            page_height = float(rgb.shape[0])
        ridge = RidgeDetector(self.config).detect(rgb)
        curvature = CurvatureSignChangeAnalyzer(self.config)
        if ridge is not None:
            curv = curvature.sign_change(cues, ridge, page_center_y, page_height)
            ridge_present = bool(
                ridge["strength"] >= float(ccfg["ridge_min_strength"])
                and ridge["contrast"] >= float(ccfg["ridge_min_contrast"])
                and ridge["support"] >= float(ccfg["ridge_min_band_support"])
                and ridge["orientation_ok"]
            )
            curv_ok = bool(curv["sign_change"])
        else:
            curv = curvature.sign_change(cues, None, page_center_y, page_height)
            ridge_present = False
            curv_ok = False
        evidence = {
            "ridge_present": ridge_present,
            "ridge_strength": float(ridge["strength"]) if ridge is not None else 0.0,
            "ridge_contrast": float(ridge["contrast"]) if ridge is not None else 0.0,
            "ridge_polarity": ridge["polarity"] if ridge is not None else None,
            "ridge_support": float(ridge["support"]) if ridge is not None else 0.0,
            "ridge_line": ridge,
            "curvature_sign_change": curv_ok,
            "curvature_left": float(curv["curvature_left"]),
            "curvature_right": float(curv["curvature_right"]),
            "sign_left": int(curv["sign_left"]),
            "sign_right": int(curv["sign_right"]),
            "curvature": curv,
            "evidence": {"ridge": ridge_present, "curvature_sign_change": curv_ok},
            "crease_detected": bool(ridge_present and curv_ok),
            "page_center_y": float(page_center_y),
            "page_height": float(page_height),
            "thresholds": {
                "ridge_min_strength": float(ccfg["ridge_min_strength"]),
                "ridge_min_contrast": float(ccfg["ridge_min_contrast"]),
                "ridge_min_band_support": float(ccfg["ridge_min_band_support"]),
                "curvature_sign_change_min_magnitude": float(
                    ccfg["curvature_sign_change_min_magnitude"]
                ),
            },
        }
        return evidence


# ---------------------------------------------------------------------------
# Splitting and block rectification
# ---------------------------------------------------------------------------


class CreaseModelBuilder:
    """Recovers the vertical-ruling cross-section for a creased page."""

    def __init__(self, config=None):
        self.config = config

    def build(
        self,
        curves,
        width_out: int,
        height_out: int,
        image_width: int,
        cues=None,
        center_x: float | None = None,
    ) -> tuple[GeneralModel | None, float]:
        """Recover the vertical-ruling cross-section for the creased page.

        The intrinsic x-origin is the page's horizontal centre unless ``center_x``
        is supplied; the flat arc-length coordinate starts at the page's left
        boundary and the crease split happens at ``CreaseBlockRectifier.split_u``.
        """
        if center_x is None and curves is not None:
            center_x = 0.5 * (float(curves.x_left) + float(curves.x_right))
        return GeneralModelBuilder(self.config).build(
            curves,
            width_out,
            height_out,
            image_width,
            cues=cues,
            center_x=center_x,
        )


class CreaseBlockRectifier:
    """Rectifies crease-page blocks and locates the crease split in flat space."""

    def __init__(self, config=None):
        self.config = config
        self.settings = CreaseSettings.from_config(config)
        self.surface_settings = SurfaceModelSettings.from_config(config)

    def split_u(self, model: GeneralModel, crease_x: float) -> float | None:
        """Flat arc-length coordinate ``u`` (in output px) of the crease column."""
        try:
            y_center = float(
                model.center_spline(np.asarray([float(crease_x)], dtype=float))[0]
            )
            u, _ = model.image_to_flat(
                np.asarray([float(crease_x)], dtype=float),
                np.asarray([y_center], dtype=float),
            )
            u = float(u[0])
        except Exception:
            return None
        if not math.isfinite(u):
            return None
        return u

    def render_block(
        self,
        rgb,
        model: GeneralModel,
        col_start: int,
        col_end: int,
        x_range: tuple[float, float],
    ) -> np.ndarray:
        """Rectify output columns ``[col_start, col_end)`` of one block (one remap)."""
        height_out = int(model.height_out)
        width_block = int(col_end - col_start)
        inset = float(self.surface_settings.get("edge_inset_px", 0.5))
        cols = np.arange(col_start, col_end, dtype=float) + 0.5
        rows = np.arange(height_out, dtype=float) + 0.5
        U = np.broadcast_to(cols[None, :], (height_out, width_block))
        V = np.broadcast_to(rows[:, None], (height_out, width_block))
        x, y = model.flat_to_image(U, V)
        x = np.clip(x, float(x_range[0]) + inset, float(x_range[1]) - inset)
        y_top = model.top_spline(x) + inset
        y_bot = model.bottom_spline(x) - inset
        y = np.clip(y, y_top, y_bot)
        map_x = (x - 0.5).astype(np.float32)
        map_y = (y - 0.5).astype(np.float32)
        return cv2.remap(
            np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8),
            map_x,
            map_y,
            interpolation=UnrollInterpolation.flag(self.config),
            borderMode=cv2.BORDER_REPLICATE,
        )

    def rectify_blocks(
        self,
        image,
        model: GeneralModel,
        crease_x: float,
        u_split: float,
    ) -> tuple[np.ndarray, dict] | None:
        """Rectify left/right blocks with the crease model and stitch them.

        The output raster keeps the model's ``width_out x height_out`` dimensions.
        Output columns ``[0, w_left)`` come from the left block and
        ``[w_left, width_out)`` from the right block; both share the flat frame
        split at the crease's arc-length coordinate ``u_split``.
        """
        ccfg = self.settings
        rgb = RgbImage.coerce(image)
        width_out = int(model.width_out)
        height_out = int(model.height_out)
        min_width = float(ccfg["splitting_min_width_fraction"]) * width_out
        u_split = float(np.clip(u_split, 0.0, float(width_out)))
        w_left = int(round(u_split))
        w_right = width_out - w_left
        if w_left < min_width or w_right < min_width:
            return None
        left = self.render_block(
            rgb,
            model,
            0,
            w_left,
            (float(model.x_left), float(crease_x)),
        )
        right = self.render_block(
            rgb,
            model,
            w_left,
            width_out,
            (float(crease_x), float(model.x_right)),
        )
        output = np.empty((height_out, width_out, 3), dtype=np.uint8)
        output[:, :w_left] = left
        output[:, w_left:] = right
        split = {
            "u_split": float(u_split),
            "w_left": int(w_left),
            "w_right": int(w_right),
            "left_x_range": [float(model.x_left), float(crease_x)],
            "right_x_range": [float(crease_x), float(model.x_right)],
            "remap_calls": 2,
        }
        return np.ascontiguousarray(output), split
