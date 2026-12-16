"""Cone and general-developable surface models + simple-to-complex selection (T6).

Surface-model selection follows ADR 0001: for a smoothly curved page the
candidate models are tried simple-to-complex,

    cylinder -> cone -> general_developable

and the first candidate whose normalized residual falls within its tolerance
wins.  All three candidate residuals are computed and returned for logging.

Candidate models
----------------
``cylinder``
    The T5 circular-cylinder perspective model
    (:meth:`cassiopeia.geom.unroll.CylinderModelFitter.fit`).  Its normalized fit
    residual against the measured boundary height profile is the candidate
    residual.
``cone``
    The synth cone family is an orthographic cone: image polar coordinates
    ``(rho, phi)`` measured from the image apex ``A_img`` unroll isometrically
    to flat polar coordinates ``(r, psi)`` around the flat apex ``A_flat``:

        psi = phi * sin(alpha),       r = rho / (k * sin(alpha))
        u = A_flat_x + r * sin(psi),  v = A_flat_y - r * cos(psi)

    The six parameters ``(A_img_x, A_img_y, sin(alpha), A_flat_x, A_flat_y, k)``
    are fitted with bounded non-linear least squares so that the page boundary
    unrolls onto the output rectangle ``[0, W] x [0, H]`` and unrolled text
    line baselines are straight and horizontal.  The RMS of the normalised
    residuals is the cone candidate residual.
``general_developable``
    Non-parametric vertical-ruling unroller.  The measured boundary height
    profile ``h(x)`` gives the cross-section up to the depth scale ``C``:

        X(x) = (x - cx) * H_out / h(x),   dZ/dx = -C * h'(x) / h(x)^2

    ``C`` is solved so that the total cross-section arc length equals the
    target flat width ``W_out`` (isometry across the page), then ``u(x)`` is
    the cumulative arc-length coordinate (isometry along rulings comes from
    mapping ``v`` linearly in the measured ruling height).  The candidate
    residual is the post-unroll text-line straightness/horizontalness
    residual (the boundary is fitted exactly by construction).  When no depth
    scale can satisfy the width constraint (e.g. cone pages) the model is
    infeasible and gets the configured large fallback residual.

``--force-model`` bypasses tolerance selection and applies the requested
model's unroller directly (the residuals are still computed and logged).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, least_squares

from cassiopeia.geom.unroll import (
    BoundaryCurveExtractor,
    BoundaryCurves,
    CylinderModel,
    CylinderModelFitter,
    GeometrySettings,
    UnrollInterpolation,
    UnrollMapping,
    UnrollResult,
)

from cassiopeia.geom.utils import RgbImage

MODEL_NAMES = ("cylinder", "cone", "general_developable")

MODEL_DEFAULTS = {
    # Selection tolerances on normalized model residuals (appended after T5
    # geometry keys so parallel geometry tickets merge cleanly).
    "model_tolerance": 0.002,
    "model_tolerance_cylinder": 0.0008,
    "model_tolerance_cone": 0.0015,
    "model_tolerance_general_developable": 0.001,
    "model_infeasible_residual": 1.0,
    # Cone fitting.
    "cone_contour_points": 160,
    "cone_max_nfev": 60,
    "cone_flat_apex_y_factor": 1.18,
    "cone_initial_scale": 0.9,
    # General-developable recovery.
    "general_boundary_samples": 600,
    "general_height_smooth_degree": 10,
    "general_depth_min": 1.0,
    "general_depth_max": 1.0e9,
}

# Deterministic multi-start for the cone least-squares fit: (apex_x frac,
# apex_y frac, sin_alpha).  The synth cone apex sits below the page centre and
# sin(alpha) is in a moderate range; a small grid removes local minima without
# relying on per-page truth.
CONE_STARTS = (
    (0.35, 0.80, 0.70),
    (0.65, 0.80, 0.70),
    (0.35, 0.95, 0.75),
    (0.65, 0.95, 0.75),
    (0.50, 0.90, 0.73),
)


class SurfaceModelSettings:
    """Merged ``[geometry]`` configuration with built-in surface-model defaults."""

    @classmethod
    def from_config(cls, config) -> dict:
        merged = dict(GeometrySettings.from_config(config))
        if isinstance(config, dict):
            section = config.get("geometry")
            if isinstance(section, dict):
                merged.update(section)
        for key, value in MODEL_DEFAULTS.items():
            merged.setdefault(key, value)
        return merged

    @classmethod
    def tolerance(cls, config, model_name: str) -> float:
        """Tolerance on the normalized residual for ``model_name``."""
        cfg = cls.from_config(config)
        key = f"model_tolerance_{model_name}"
        if key in cfg and cfg[key] is not None:
            return float(cfg[key])
        return float(cfg["model_tolerance"])

    @classmethod
    def finite_residual(cls, value, fallback: float) -> float:
        """Guard a normalized residual to a finite non-negative value."""
        try:
            val = float(value)
        except (TypeError, ValueError):
            return float(fallback)
        if not math.isfinite(val) or val < 0.0:
            return float(fallback)
        return val


class PageContourSampler:
    """Samples the page boundary contour on a dark-canvas page."""

    def __init__(self, config=None):
        self.settings = SurfaceModelSettings.from_config(config)

    def sample(self, image, n_points: int = 160) -> np.ndarray | None:
        """Sample the page boundary contour (continuous pixel coordinates).

        Returns an ``(N, 2)`` float array of points uniformly sampled around the
        outer contour of the page on a dark canvas, or ``None`` when the image has
        no dark canvas border / no large page component.
        """
        cfg = self.settings
        rgb = RgbImage.coerce(image)
        height, width = rgb.shape[:2]
        if height < 16 or width < 16:
            return None
        border = np.concatenate(
            [rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0
        ).astype(np.float32)
        bg = np.median(border, axis=0)
        near_bg = (
            np.abs(border - bg[None, :]).max(axis=1)
            < float(cfg["dark_canvas_background_tolerance"])
        ).mean()
        if not (
            float(bg.mean()) < float(cfg["dark_canvas_max_mean"])
            and float(near_bg) > float(cfg["dark_canvas_border_uniformity_min"])
        ):
            return None
        diff = np.abs(rgb.astype(np.int16) - bg[None, None, :].astype(np.int16)).max(axis=2)
        foreground = (diff > float(cfg["boundary_background_diff"])).astype(np.uint8) * 255
        foreground = cv2.morphologyEx(
            foreground, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8)
        )
        contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        if float(cv2.contourArea(contour)) < float(
            cfg["boundary_min_area_fraction"]
        ) * width * height:
            return None
        pts = contour.reshape(-1, 2).astype(float) + 0.5
        if len(pts) < 8:
            return None
        n = max(16, min(int(n_points), len(pts)))
        idx = np.linspace(0, len(pts) - 1, n).round().astype(int)
        return pts[idx]


class TextLineResidualMeasurer:
    """Straightness/horizontalness residuals of unrolled text-line baselines."""

    @classmethod
    def line_points(cls, cues) -> list[np.ndarray]:
        """Extract text-line baseline polylines from a cue result (if any)."""
        if cues is None:
            return []
        lines = getattr(cues, "text_lines", None) or []
        out: list[np.ndarray] = []
        for line in lines:
            if not isinstance(line, dict):
                continue
            points = line.get("points")
            if points is None:
                continue
            try:
                arr = np.asarray(points, dtype=float).reshape(-1, 2)
            except (TypeError, ValueError):
                continue
            if len(arr) >= 2 and np.all(np.isfinite(arr)):
                out.append(arr)
        return out

    @classmethod
    def detrended(cls, u, v, diagonal: float) -> np.ndarray:
        """Perpendicular (vertical) residuals of unrolled baseline points to a line."""
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)
        if len(u) < 2 or not np.all(np.isfinite(u)) or not np.all(np.isfinite(v)):
            return np.zeros(0, dtype=float)
        if float(np.ptp(u)) < 1e-6:
            return np.zeros(0, dtype=float)
        matrix = np.vstack([u, np.ones_like(u)]).T
        try:
            coef, *_ = np.linalg.lstsq(matrix, v, rcond=None)
        except np.linalg.LinAlgError:
            return np.zeros(0, dtype=float)
        return (v - matrix @ coef) / max(diagonal, 1e-9)

    @classmethod
    def rms(cls, image_to_flat, line_points, diagonal: float) -> float:
        """RMS straightness/horizontalness residual of text lines after unrolling."""
        chunks = []
        for pts in line_points:
            try:
                u, v = image_to_flat(pts[:, 0], pts[:, 1])
            except Exception:
                continue
            res = cls.detrended(u, v, diagonal)
            if res.size:
                chunks.append(res)
        if not chunks:
            return 0.0
        stacked = np.concatenate(chunks)
        return float(np.sqrt(np.mean(stacked ** 2)))


# ---------------------------------------------------------------------------
# Cone model
# ---------------------------------------------------------------------------


@dataclass
class ConeModel:
    """Fitted orthographic-cone polar unrolling model."""

    apex_img_x: float
    apex_img_y: float
    sin_alpha: float
    apex_flat_x: float
    apex_flat_y: float
    k: float
    width_out: int
    height_out: int
    fit_rms_normalized: float
    n_boundary_points: int = 0
    n_line_points: int = 0

    def image_to_flat(self, x, y):
        """Unroll image coordinates to flat output coordinates ``(u, v)``."""
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        dx = x_arr - self.apex_img_x
        dy = y_arr - self.apex_img_y
        rho = np.hypot(dx, dy)
        phi = np.arctan2(dx, -dy)
        psi = phi * self.sin_alpha
        r = rho / (self.k * self.sin_alpha)
        u = self.apex_flat_x + r * np.sin(psi)
        v = self.apex_flat_y - r * np.cos(psi)
        return u, v

    def flat_to_image(self, u, v):
        """Map flat output coordinates ``(u, v)`` back to image coordinates."""
        u_arr = np.asarray(u, dtype=float)
        v_arr = np.asarray(v, dtype=float)
        du = u_arr - self.apex_flat_x
        dv = v_arr - self.apex_flat_y
        r = np.hypot(du, dv)
        psi = np.arctan2(du, -dv)
        phi = psi / self.sin_alpha
        rho = self.k * self.sin_alpha * r
        x = self.apex_img_x + rho * np.sin(phi)
        y = self.apex_img_y - rho * np.cos(phi)
        return x, y

    def remap_maps(self, inset_px: float = 0.5):
        """Return float32 ``(map_x, map_y)`` for a single ``cv2.remap`` call."""
        cols = np.arange(self.width_out, dtype=float) + 0.5
        rows = np.arange(self.height_out, dtype=float) + 0.5
        u = np.broadcast_to(cols[None, :], (self.height_out, self.width_out))
        v = np.broadcast_to(rows[:, None], (self.height_out, self.width_out))
        inset = max(0.0, float(inset_px))
        u_clip = np.clip(u, inset, float(self.width_out) - inset)
        v_clip = np.clip(v, inset, float(self.height_out) - inset)
        x, y = self.flat_to_image(u_clip, v_clip)
        return (x - 0.5).astype(np.float32), (y - 0.5).astype(np.float32)

    def diagnostics(self) -> dict:
        return {
            "apex_img": [float(self.apex_img_x), float(self.apex_img_y)],
            "sin_alpha": float(self.sin_alpha),
            "apex_flat": [float(self.apex_flat_x), float(self.apex_flat_y)],
            "scale_k": float(self.k),
            "fit_residual_normalized": float(self.fit_rms_normalized),
            "boundary_points": int(self.n_boundary_points),
            "line_points": int(self.n_line_points),
        }


@dataclass
class ConeUnrollResult:
    """Result of unrolling one page with the cone model."""

    image: np.ndarray
    mapping: ConeModel
    model: ConeModel
    remap_calls: int = 1

    def flat_to_image(self, u, v):
        return self.mapping.flat_to_image(u, v)

    def image_to_flat(self, x, y):
        return self.mapping.image_to_flat(x, y)


class ConeModelFitter:
    """Fits the orthographic-cone polar unrolling model from boundary + cues."""

    def __init__(self, config=None):
        self.config = config
        self.settings = SurfaceModelSettings.from_config(config)

    def fit(
        self,
        image,
        cues=None,
        width_out: int | None = None,
        height_out: int | None = None,
    ) -> tuple[ConeModel | None, float]:
        """Fit the cone unrolling parameters from the image boundary + text cues.

        Returns ``(model_or_None, normalized_residual)``.  When the fit cannot be
        evaluated the normalized residual is the configured infeasible fallback.
        """
        cfg = self.settings
        fallback = float(cfg["model_infeasible_residual"])
        rgb = RgbImage.coerce(image)
        height_img, width_img = rgb.shape[:2]
        width = int(width_out if width_out is not None else width_img)
        height = int(height_out if height_out is not None else height_img)
        if width <= 0 or height <= 0:
            return None, fallback
        boundary_pts = PageContourSampler(self.config).sample(
            rgb, int(cfg["cone_contour_points"])
        )
        if boundary_pts is None:
            return None, fallback
        line_points = TextLineResidualMeasurer.line_points(cues)
        width_f = float(width)
        height_f = float(height)
        diagonal = math.hypot(width_f, height_f)

        lo = np.array(
            [
                0.0,
                0.2 * height_img,
                0.2,
                0.0,
                0.7 * height_f,
                0.2,
            ],
            dtype=float,
        )
        hi = np.array(
            [
                float(width_img),
                1.5 * height_img,
                0.98,
                width_f,
                2.0 * height_f,
                5.0,
            ],
            dtype=float,
        )
        flat_y0 = float(cfg["cone_flat_apex_y_factor"]) * height_f
        k0 = float(cfg["cone_initial_scale"])
        max_nfev = int(cfg["cone_max_nfev"])
        best = None
        for fx, fy, s0 in CONE_STARTS:
            p0 = np.array(
                [
                    fx * width_img,
                    fy * height_img,
                    s0,
                    0.5 * width_f,
                    flat_y0,
                    k0,
                ],
                dtype=float,
            )
            p0 = np.clip(
                p0,
                lo + 1e-6 * np.maximum(np.abs(lo), 1.0),
                hi - 1e-6 * np.maximum(np.abs(hi), 1.0),
            )
            try:
                result = least_squares(
                    self._residual_vector,
                    p0,
                    args=(boundary_pts, line_points, width_f, height_f, diagonal),
                    bounds=(lo, hi),
                    x_scale="jac",
                    max_nfev=max_nfev,
                    xtol=1e-10,
                    ftol=1e-10,
                )
            except (ValueError, np.linalg.LinAlgError):
                continue
            if not np.all(np.isfinite(result.x)) or not np.all(np.isfinite(result.fun)):
                continue
            if best is None or result.cost < best.cost:
                best = result
        if best is None:
            return None, fallback
        residual = float(np.sqrt(np.mean(best.fun ** 2)))
        residual = SurfaceModelSettings.finite_residual(residual, fallback)
        p = best.x
        model = ConeModel(
            apex_img_x=float(p[0]),
            apex_img_y=float(p[1]),
            sin_alpha=float(p[2]),
            apex_flat_x=float(p[3]),
            apex_flat_y=float(p[4]),
            k=float(p[5]),
            width_out=width,
            height_out=height,
            fit_rms_normalized=residual,
            n_boundary_points=int(len(boundary_pts)),
            n_line_points=int(sum(len(p) for p in line_points)),
        )
        return model, residual

    def _residual_vector(
        self, params, boundary_pts, line_points, width, height, diagonal
    ):
        aix, aiy, sin_alpha, afx, afy, k = params
        if sin_alpha <= 0.0 or k <= 0.0:
            return np.full(len(boundary_pts) + len(line_points) * 9 + 1, 1e4)

        def unroll(pts):
            dx = pts[:, 0] - aix
            dy = pts[:, 1] - aiy
            rho = np.hypot(dx, dy)
            phi = np.arctan2(dx, -dy)
            psi = phi * sin_alpha
            r = rho / (k * sin_alpha)
            return afx + r * np.sin(psi), afy - r * np.cos(psi)

        ub, vb = unroll(boundary_pts)
        bnd = self._boundary_rectangle_residual(ub, vb, width, height, diagonal)
        if not np.all(np.isfinite(bnd)):
            return np.full(len(bnd) + len(line_points) * 9 + 1, 1e4)
        chunks = [bnd]
        for pts in line_points:
            ul, vl = unroll(pts)
            res = TextLineResidualMeasurer.detrended(ul, vl, diagonal)
            if res.size == 0:
                res = np.zeros(len(pts), dtype=float)
            chunks.append(res)
        return np.concatenate(chunks)

    @staticmethod
    def _boundary_rectangle_residual(u, v, width: float, height: float, diagonal: float):
        """Distance of unrolled image-boundary points to the output rectangle."""
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)
        dist = np.minimum(
            np.minimum(np.abs(u), np.abs(u - width)),
            np.minimum(np.abs(v), np.abs(v - height)),
        )
        return np.where(np.isfinite(dist), dist, 1.0) / max(diagonal, 1e-9)


class ConeUnroller:
    """Unrolls a cone page with the fitted polar model."""

    def __init__(self, config=None):
        self.config = config
        self.settings = SurfaceModelSettings.from_config(config)

    def unroll(
        self,
        image,
        cues=None,
        model: ConeModel | None = None,
        width_out: int | None = None,
        height_out: int | None = None,
    ) -> ConeUnrollResult | None:
        """Unroll a cone page with the fitted polar model (one ``cv2.remap``)."""
        rgb = RgbImage.coerce(image)
        if width_out is None:
            width_out = rgb.shape[1]
        if height_out is None:
            height_out = rgb.shape[0]
        if model is None:
            model, _ = ConeModelFitter(self.config).fit(
                rgb, cues=cues, width_out=width_out, height_out=height_out
            )
        if model is None:
            return None
        return self.render(rgb, model)

    def render(self, rgb, model: ConeModel) -> ConeUnrollResult:
        """Render the unrolled page for a fitted cone model (one ``cv2.remap``)."""
        inset = float(self.settings.get("edge_inset_px", 0.5))
        map_x, map_y = model.remap_maps(inset_px=inset)
        rectified = cv2.remap(
            np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8),
            map_x,
            map_y,
            interpolation=UnrollInterpolation.flag(self.config),
            borderMode=cv2.BORDER_REPLICATE,
        )
        return ConeUnrollResult(
            image=np.ascontiguousarray(rectified),
            mapping=model,
            model=model,
            remap_calls=1,
        )


# ---------------------------------------------------------------------------
# General developable model (vertical rulings, non-parametric cross-section)
# ---------------------------------------------------------------------------


@dataclass
class GeneralModel:
    """Recovered non-parametric vertical-ruling developable surface.

    ``x_grid`` are image x positions along the page width; ``u_curve`` is the
    cumulative cross-section arc length (flat output x coordinate, 0..W_out).
    """

    x_grid: np.ndarray = field(repr=False)
    u_curve: np.ndarray = field(repr=False)
    x_left: float
    x_right: float
    center_spline: CubicSpline = field(repr=False)
    height_spline: CubicSpline = field(repr=False)
    top_spline: CubicSpline = field(repr=False)
    bottom_spline: CubicSpline = field(repr=False)
    width_out: int
    height_out: int
    depth_scale: float
    center_x: float
    fit_rms_normalized: float = 0.0

    def image_to_flat(self, x, y):
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        u = np.interp(x_arr, self.x_grid, self.u_curve)
        x0, x1 = float(self.x_grid[0]), float(self.x_grid[-1])
        u0, u1 = float(self.u_curve[0]), float(self.u_curve[-1])
        slope_l = (self.u_curve[1] - self.u_curve[0]) / (
            self.x_grid[1] - self.x_grid[0]
        )
        slope_r = (self.u_curve[-1] - self.u_curve[-2]) / (
            self.x_grid[-1] - self.x_grid[-2]
        )
        u = np.where(x_arr < x0, u0 + (x_arr - x0) * slope_l, u)
        u = np.where(x_arr > x1, u1 + (x_arr - x1) * slope_r, u)
        h = self.height_spline(x_arr)
        y_center = self.center_spline(x_arr)
        v = ((y_arr - y_center) / h + 0.5) * float(self.height_out)
        return u, v

    def flat_to_image(self, u, v):
        u_arr = np.asarray(u, dtype=float)
        v_arr = np.asarray(v, dtype=float)
        x = np.interp(u_arr, self.u_curve, self.x_grid)
        u0, u1 = float(self.u_curve[0]), float(self.u_curve[-1])
        x0, x1 = float(self.x_grid[0]), float(self.x_grid[-1])
        slope_l = (self.x_grid[1] - self.x_grid[0]) / (
            self.u_curve[1] - self.u_curve[0]
        )
        slope_r = (self.x_grid[-1] - self.x_grid[-2]) / (
            self.u_curve[-1] - self.u_curve[-2]
        )
        x = np.where(u_arr < u0, x0 + (u_arr - u0) * slope_l, x)
        x = np.where(u_arr > u1, x1 + (u_arr - u1) * slope_r, x)
        y_center = self.center_spline(x)
        h = self.height_spline(x)
        y = y_center + (v_arr / float(self.height_out) - 0.5) * h
        return x, y

    def remap_maps(self, inset_px: float = 0.5):
        cols = np.arange(self.width_out, dtype=float) + 0.5
        rows = np.arange(self.height_out, dtype=float) + 0.5
        u = np.broadcast_to(cols[None, :], (self.height_out, self.width_out))
        v = np.broadcast_to(rows[:, None], (self.height_out, self.width_out))
        inset = max(0.0, float(inset_px))
        u_clip = np.clip(u, inset, float(self.width_out) - inset)
        v_clip = np.clip(v, inset, float(self.height_out) - inset)
        x, y = self.flat_to_image(u_clip, v_clip)
        x = np.clip(x, self.x_left + inset, self.x_right - inset)
        y_top = self.top_spline(x) + inset
        y_bot = self.bottom_spline(x) - inset
        y = np.clip(y, y_top, y_bot)
        return (x - 0.5).astype(np.float32), (y - 0.5).astype(np.float32)

    def diagnostics(self) -> dict:
        return {
            "center_x": float(self.center_x),
            "depth_scale": float(self.depth_scale),
            "fit_residual_normalized": float(self.fit_rms_normalized),
            "x_range": [float(self.x_left), float(self.x_right)],
        }


@dataclass
class GeneralUnrollResult:
    """Result of unrolling one page with the general-developable model."""

    image: np.ndarray
    mapping: GeneralModel
    model: GeneralModel
    curves: BoundaryCurves | None = None
    remap_calls: int = 1

    def flat_to_image(self, u, v):
        return self.mapping.flat_to_image(u, v)

    def image_to_flat(self, x, y):
        return self.mapping.image_to_flat(x, y)


class GeneralModelBuilder:
    """Recovers the non-parametric vertical-ruling model from boundary curves."""

    def __init__(self, config=None):
        self.settings = SurfaceModelSettings.from_config(config)

    def build(
        self,
        curves: BoundaryCurves,
        width_out: int,
        height_out: int,
        image_width: int,
        cues=None,
        center_x: float | None = None,
    ) -> tuple[GeneralModel | None, float]:
        """Recover the non-parametric vertical-ruling model from boundary curves.

        Returns ``(model_or_None, normalized_residual)``.  ``model`` is ``None``
        when no depth scale satisfies the width/arc-length constraint (the
        boundary height profile is incompatible with a vertical-ruling developable
        such as a cone); the returned residual is then the infeasible fallback.
        """
        cfg = self.settings
        fallback = float(cfg["model_infeasible_residual"])
        if curves is None or width_out <= 0 or height_out <= 0:
            return None, fallback
        xs = np.asarray(curves.xs, dtype=float)
        if len(xs) < 8:
            return None, fallback
        height_arr = np.asarray(curves.y_bottom - curves.y_top, dtype=float)
        width_f = float(width_out)
        height_f = float(height_out)
        diagonal = math.hypot(width_f, height_f)
        n = max(64, min(int(cfg["general_boundary_samples"]), 4000))
        x_grid = np.linspace(float(curves.x_left), float(curves.x_right), n)
        # The boundary height profile h(x) is smooth; fitting a polynomial removes
        # pixel-level staircase noise whose derivative would otherwise inflate the
        # cross-section arc length and distort the recovered flat coordinate.
        smooth_degree = int(cfg.get("general_height_smooth_degree", 0) or 0)
        if 2 <= smooth_degree < len(xs) - 1:
            xs_center = float(np.mean(xs))
            xs_scale = float(np.std(xs))
            if xs_scale <= 1e-9:
                xs_scale = 1.0
            coef = np.polyfit((xs - xs_center) / xs_scale, height_arr, smooth_degree)
            height_spline = CubicSpline(
                x_grid,
                np.polyval(coef, (x_grid - xs_center) / xs_scale),
                extrapolate=True,
            )
        else:
            height_spline = CubicSpline(xs, height_arr, extrapolate=True)
        hd = height_spline(x_grid)
        if not np.all(np.isfinite(hd)) or np.any(hd <= 1e-6):
            return None, fallback
        dhd = height_spline(x_grid, 1)
        if center_x is None:
            center_x = float(image_width) / 2.0
        else:
            center_x = float(center_x)
        X = (x_grid - center_x) * height_f / hd
        dXdx = np.gradient(X, x_grid)

        def total_arc_length(depth_scale: float) -> float:
            dZdx = -depth_scale * dhd / (hd * hd)
            return float(np.trapezoid(np.hypot(dXdx, dZdx), x_grid))

        c_lo = float(cfg["general_depth_min"])
        c_hi = float(cfg["general_depth_max"])
        if c_lo <= 0.0:
            c_lo = 1e-3
        if c_hi <= c_lo:
            c_hi = c_lo * 1e6
        if total_arc_length(c_lo) >= width_f:
            return None, fallback
        for _ in range(8):
            if total_arc_length(c_hi) >= width_f:
                break
            c_hi *= 10.0
        if total_arc_length(c_hi) < width_f:
            return None, fallback
        try:
            depth_scale = float(
                brentq(
                    lambda c: total_arc_length(c) - width_f,
                    c_lo,
                    c_hi,
                    xtol=1e-9,
                    rtol=1e-9,
                    maxiter=100,
                )
            )
        except ValueError:
            return None, fallback
        integrand = np.hypot(dXdx, -depth_scale * dhd / (hd * hd))
        cumulative = np.concatenate(
            [[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(x_grid))]
        )
        if not np.isfinite(cumulative[-1]) or cumulative[-1] <= 0.0:
            return None, fallback
        u_curve = cumulative / cumulative[-1] * width_f
        if np.any(np.diff(u_curve) <= 0.0):
            return None, fallback

        model = GeneralModel(
            x_grid=x_grid,
            u_curve=u_curve,
            x_left=float(curves.x_left),
            x_right=float(curves.x_right),
            center_spline=curves.center_spline,
            height_spline=height_spline,
            top_spline=curves.top_spline,
            bottom_spline=curves.bottom_spline,
            width_out=int(width_out),
            height_out=int(height_out),
            depth_scale=depth_scale,
            center_x=center_x,
        )
        residual = TextLineResidualMeasurer.rms(
            model.image_to_flat,
            TextLineResidualMeasurer.line_points(cues),
            diagonal,
        )
        residual = SurfaceModelSettings.finite_residual(residual, fallback)
        model.fit_rms_normalized = residual
        return model, residual


class GeneralUnroller:
    """Unrolls a general-developable page with the recovered vertical-ruling model."""

    def __init__(self, config=None):
        self.config = config
        self.settings = SurfaceModelSettings.from_config(config)

    def unroll(
        self,
        image,
        cues=None,
        curves: BoundaryCurves | None = None,
        model: GeneralModel | None = None,
        width_out: int | None = None,
        height_out: int | None = None,
    ) -> GeneralUnrollResult | None:
        """Unroll a general-developable page (one ``cv2.remap``)."""
        rgb = RgbImage.coerce(image)
        if width_out is None:
            width_out = rgb.shape[1]
        if height_out is None:
            height_out = rgb.shape[0]
        if curves is None:
            curves = BoundaryCurveExtractor(self.config).extract(rgb)
        if curves is None:
            return None
        if model is None:
            model, _ = GeneralModelBuilder(self.config).build(
                curves,
                width_out,
                height_out,
                rgb.shape[1],
                cues=cues,
            )
        if model is None:
            return None
        return self.render(rgb, model, curves)

    def render(
        self, rgb, model: GeneralModel, curves: BoundaryCurves | None
    ) -> GeneralUnrollResult:
        """Render the unrolled page for a recovered general model (one remap)."""
        inset = float(self.settings.get("edge_inset_px", 0.5))
        map_x, map_y = model.remap_maps(inset_px=inset)
        rectified = cv2.remap(
            np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8),
            map_x,
            map_y,
            interpolation=UnrollInterpolation.flag(self.config),
            borderMode=cv2.BORDER_REPLICATE,
        )
        return GeneralUnrollResult(
            image=np.ascontiguousarray(rectified),
            mapping=model,
            model=model,
            curves=curves,
            remap_calls=1,
        )


# ---------------------------------------------------------------------------
# Model evaluation and simple-to-complex selection
# ---------------------------------------------------------------------------


@dataclass
class ModelEvaluation:
    """All fitted candidate models + their normalized residuals for one page."""

    residuals: dict[str, float]
    cylinder: CylinderModel | None = None
    cone: ConeModel | None = None
    general: GeneralModel | None = None
    curves: BoundaryCurves | None = None
    width_out: int = 0
    height_out: int = 0

    def models(self) -> dict:
        return {
            "cylinder": self.cylinder,
            "cone": self.cone,
            "general_developable": self.general,
        }

    def fit_summary(self) -> dict:
        out = {}
        for name, model in self.models().items():
            if model is None:
                out[name] = {"available": False}
            else:
                summary = {"available": True}
                try:
                    summary.update(model.diagnostics())
                except Exception:
                    pass
                out[name] = summary
        return out


@dataclass
class ModelSelection:
    """Chosen surface model (or ``None``) and the reason it was chosen."""

    model_name: str | None
    residuals: dict[str, float]
    forced: bool
    reason: str


class SurfaceModelEvaluator:
    """Fits and evaluates all candidate surface models for one page."""

    def __init__(self, config=None):
        self.config = config
        self.settings = SurfaceModelSettings.from_config(config)

    def evaluate(
        self,
        image,
        cues=None,
        curves: BoundaryCurves | None = None,
        width_out: int | None = None,
        height_out: int | None = None,
        center_x: float | None = None,
    ) -> ModelEvaluation:
        """Fit/evaluate all three candidate surface models and their residuals."""
        cfg = self.settings
        fallback = float(cfg["model_infeasible_residual"])
        rgb = RgbImage.coerce(image)
        if width_out is None:
            width_out = rgb.shape[1]
        if height_out is None:
            height_out = rgb.shape[0]
        width_out = int(width_out)
        height_out = int(height_out)
        if curves is None:
            curves = BoundaryCurveExtractor(self.config).extract(rgb)

        cylinder_model = None
        cylinder_residual = fallback
        if curves is not None:
            cylinder_model = CylinderModelFitter(self.config).fit(
                curves, width_out, height_out
            )
            if cylinder_model is not None:
                cylinder_residual = SurfaceModelSettings.finite_residual(
                    cylinder_model.fit_rms_normalized, fallback
                )

        cone_model, cone_residual = ConeModelFitter(self.config).fit(
            rgb,
            cues=cues,
            width_out=width_out,
            height_out=height_out,
        )
        cone_residual = SurfaceModelSettings.finite_residual(cone_residual, fallback)

        general_model = None
        general_residual = fallback
        if curves is not None:
            general_model, general_residual = GeneralModelBuilder(self.config).build(
                curves,
                width_out,
                height_out,
                rgb.shape[1],
                cues=cues,
                center_x=center_x,
            )
        general_residual = SurfaceModelSettings.finite_residual(
            general_residual, fallback
        )

        residuals = {
            "cylinder": float(cylinder_residual),
            "cone": float(cone_residual),
            "general_developable": float(general_residual),
        }
        return ModelEvaluation(
            residuals=residuals,
            cylinder=cylinder_model,
            cone=cone_model,
            general=general_model,
            curves=curves,
            width_out=width_out,
            height_out=height_out,
        )


class SurfaceModelSelector:
    """Selects the first surface model (simple to complex) within tolerance."""

    def __init__(self, config=None):
        self.config = config

    def choose(
        self, evaluation: ModelEvaluation, force_model: str | None = None
    ) -> ModelSelection:
        """Select the first candidate (simple to complex) within tolerance."""
        if force_model is not None:
            if force_model not in MODEL_NAMES:
                raise ValueError(
                    f"unknown surface model {force_model!r}; expected one of "
                    f"{', '.join(MODEL_NAMES)}"
                )
            return ModelSelection(
                model_name=force_model,
                residuals=dict(evaluation.residuals),
                forced=True,
                reason="forced",
            )
        models = evaluation.models()
        for name in MODEL_NAMES:
            if models.get(name) is None:
                continue
            tol = SurfaceModelSettings.tolerance(self.config, name)
            residual = float(evaluation.residuals.get(name, math.inf))
            if math.isfinite(residual) and residual <= tol:
                return ModelSelection(
                    model_name=name,
                    residuals=dict(evaluation.residuals),
                    forced=False,
                    reason="within_tolerance",
                )
        available = [
            name for name in MODEL_NAMES if models.get(name) is not None
        ]
        if available:
            best = min(
                available,
                key=lambda name: float(evaluation.residuals.get(name, math.inf)),
            )
            return ModelSelection(
                model_name=best,
                residuals=dict(evaluation.residuals),
                forced=False,
                reason="fallback_min_residual",
            )
        return ModelSelection(
            model_name=None,
            residuals=dict(evaluation.residuals),
            forced=False,
            reason="no_model_available",
        )


class SurfaceModelRenderer:
    """Renders the unrolled page for a previously evaluated/chosen model."""

    def __init__(self, config=None):
        self.config = config
        self.settings = SurfaceModelSettings.from_config(config)

    def render(
        self,
        image,
        curves: BoundaryCurves | None,
        evaluation: ModelEvaluation,
        model_name: str | None,
    ):
        """Render the unrolled page for a previously evaluated/chosen model.

        Returns the unroll result (with ``image``, ``mapping``, ``model``) or
        ``None`` when the chosen model is unavailable for this page.
        """
        if model_name not in MODEL_NAMES:
            return None
        rgb = RgbImage.coerce(image)
        models = evaluation.models()
        model = models.get(model_name)
        if model is None:
            return None
        if model_name == "cylinder":
            if curves is None:
                return None
            return self._render_cylinder(
                rgb,
                curves,
                model,
                evaluation.width_out,
                evaluation.height_out,
            )
        if model_name == "cone":
            return ConeUnroller(self.config).render(rgb, model)
        return GeneralUnroller(self.config).render(rgb, model, curves)

    def _render_cylinder(
        self,
        rgb,
        curves: BoundaryCurves,
        model: CylinderModel,
        width_out: int,
        height_out: int,
    ) -> UnrollResult:
        mapping = UnrollMapping.from_model(model, curves, width_out, height_out)
        inset = float(self.settings.get("edge_inset_px", 0.5))
        map_x, map_y = mapping.remap_maps(inset_px=inset)
        rectified = cv2.remap(
            np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8),
            map_x,
            map_y,
            interpolation=UnrollInterpolation.flag(self.config),
            borderMode=cv2.BORDER_REPLICATE,
        )
        return UnrollResult(
            image=np.ascontiguousarray(rectified),
            mapping=mapping,
            model=model,
            curves=curves,
            remap_calls=1,
        )


__all__ = [
    "MODEL_NAMES",
    "ConeModel",
    "ConeModelFitter",
    "ConeUnrollResult",
    "ConeUnroller",
    "GeneralModel",
    "GeneralModelBuilder",
    "GeneralUnrollResult",
    "GeneralUnroller",
    "ModelEvaluation",
    "ModelSelection",
    "PageContourSampler",
    "SurfaceModelEvaluator",
    "SurfaceModelRenderer",
    "SurfaceModelSelector",
    "SurfaceModelSettings",
    "TextLineResidualMeasurer",
]
