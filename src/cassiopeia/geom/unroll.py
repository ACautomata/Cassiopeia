"""Cylindrical isometric unrolling of smoothly curved pages (T5, ADR 0003).

Model
-----
For the synth cylinder family (and any vertical-ruling generalized cylinder
seen by a perspective camera) a flat source point ``(u, v)`` (source page
pixels, origin top-left) maps to image coordinates

    x = cx + F * X(u) / (D + Z(u))
    y = yc(x) + (v / H_flat - 0.5) * h(u),   h(u) = F * H_flat / (D + Z(u))

where ``X(u), Z(u)`` is the cross-section curve parametrised by arc length
``u`` and ``F`` is the effective focal length in image pixels.  For a circular
cylinder of radius ``R`` (the cross-section closest point at page centre):

    X(u) = R * sin((u - W_flat/2) / R)
    Z(u) = R * (1 - cos((u - W_flat/2) / R))

Estimating the surface from the image
-------------------------------------
The page boundary top/bottom curves give the vertical magnification profile
``h(x)`` (height along the rulings).  For the circular-cylinder model the
parameters ``(cx, F, D, R)`` are fitted to ``h(x)`` and the page x-extent by
non-linear least squares (``scipy.optimize.least_squares``).  The model's
``u`` parameter *is* arc length along the cross-section/rulings, so the
resulting flat frame is isometric: arc length along every ruling and across
every horizontal line is preserved.  Output pixel ``(u_out, v_out)`` maps to
image ``(x, y)`` and the whole page is resampled exactly once with
``cv2.remap``.

Residuals
---------
``CylinderModel.fit_rms_px`` is the RMS mismatch of the fitted model height
profile against the measured boundary height profile (plus endpoint
constraints).  Normalised by the page diagonal it is the internal
``isometric_deviation`` used when no synth truth sidecar is supplied.  When
truth is supplied, :class:`TruthDeviationEvaluator` samples the truth
deformation field, maps the image points back through this unroller's inverse
mapping, and reports the RMS flat-coordinate error relative to the true source
page coordinates, normalised by the output page diagonal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from cassiopeia.geom.utils import RgbImage

GEOMETRY_DEFAULTS = {
    "isometric_tolerance": 0.002,
    "boundary_smoothing_window": 41,
    "boundary_smoothing_polyorder": 4,
    "boundary_background_diff": 40.0,
    "boundary_min_area_fraction": 0.1,
    "boundary_min_column_fill_fraction": 0.3,
    "boundary_endpoint_weight": 5.0,
    "depth_solve_min_factor": 0.1,
    "depth_solve_max_factor": 50.0,
    "focal_bounds_factor": [0.05, 50.0],
    "radius_bounds_factor": [0.1, 100.0],
    "unroll_interpolation": "linear",
    "edge_inset_px": 0.5,
    "dark_canvas_max_mean": 100.0,
    "dark_canvas_border_uniformity_min": 0.5,
    "dark_canvas_background_tolerance": 25.0,
}


class GeometrySettings:
    """Merged ``[geometry]`` configuration with built-in unroll defaults."""

    @classmethod
    def from_config(cls, config) -> dict:
        merged = dict(GEOMETRY_DEFAULTS)
        if isinstance(config, dict):
            section = config.get("geometry")
            if isinstance(section, dict):
                merged.update(section)
        return merged


@dataclass
class BoundaryCurves:
    """Smoothed page top/bottom boundary curves over the page x-range."""

    xs: np.ndarray
    y_top: np.ndarray
    y_bottom: np.ndarray
    x_left: float
    x_right: float
    background_rgb: tuple[float, float, float]
    height_sag: float
    height_linear_residual: float
    smoothing_window: int
    top_spline: CubicSpline = field(repr=False)
    bottom_spline: CubicSpline = field(repr=False)
    center_spline: CubicSpline = field(repr=False)

    def center_y(self, x):
        """Smoothed vertical centreline ``(y_top + y_bottom) / 2`` at ``x``."""
        return self.center_spline(np.asarray(x, dtype=float))

    def height_at(self, x):
        """Smoothed measured page height ``y_bottom - y_top`` at ``x``."""
        x = np.asarray(x, dtype=float)
        return self.bottom_spline(x) - self.top_spline(x)

    def summary(self) -> dict:
        h = self.y_bottom - self.y_top
        return {
            "columns": int(len(self.xs)),
            "x_range": [float(self.xs[0]), float(self.xs[-1])],
            "x_left": float(self.x_left),
            "x_right": float(self.x_right),
            "y_top_range": [float(self.y_top.min()), float(self.y_top.max())],
            "y_bottom_range": [float(self.y_bottom.min()), float(self.y_bottom.max())],
            "height_min": float(h.min()),
            "height_max": float(h.max()),
            "height_median": float(np.median(h)),
            "height_sag": float(self.height_sag),
            "height_linear_residual": float(self.height_linear_residual),
            "smoothing_window": int(self.smoothing_window),
        }


class BoundaryCurveExtractor:
    """Detects the page top/bottom boundary curves on a dark-canvas page."""

    def __init__(self, config=None):
        self.settings = GeometrySettings.from_config(config)

    def extract(self, image) -> BoundaryCurves | None:
        """Detect the page boundary curves (top/bottom) on a dark-canvas page.

        Returns ``None`` when the image has no dark canvas border or no page with
        sufficient area is found.  Boundary curves are measured per pixel column
        at sub-pixel midpoint accuracy (the synth mask is hard-edged, so the
        continuous boundary lies within half a pixel of the measured pixel edge)
        and smoothed with a Savitzky-Golay filter.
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
        is_dark_canvas = (
            float(bg.mean()) < float(cfg["dark_canvas_max_mean"])
            and float(near_bg) > float(cfg["dark_canvas_border_uniformity_min"])
        )
        if not is_dark_canvas:
            return None

        diff = np.abs(rgb.astype(np.int16) - bg[None, None, :].astype(np.int16)).max(axis=2)
        foreground = (diff > float(cfg["boundary_background_diff"])).astype(np.uint8) * 255
        foreground = cv2.morphologyEx(
            foreground, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8)
        )
        contours, _ = cv2.findContours(
            foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area < float(cfg["boundary_min_area_fraction"]) * width * height:
            return None
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)

        cols_with_page = np.nonzero(mask.any(axis=0))[0]
        if len(cols_with_page) < 8:
            return None
        i_left, i_right = int(cols_with_page[0]), int(cols_with_page[-1])

        min_fill = float(cfg["boundary_min_column_fill_fraction"]) * height
        xs = []
        tops = []
        bottoms = []
        for col in range(i_left, i_right + 1):
            ys = np.nonzero(mask[:, col])[0]
            if len(ys) < min_fill:
                continue
            # Pixel centres are at +0.5; the continuous boundary lies within half
            # a pixel of the first/last page pixel edge.
            xs.append(col + 0.5)
            tops.append(float(ys[0]))
            bottoms.append(float(ys[-1] + 1))
        if len(xs) < 16:
            return None
        xs_arr = np.asarray(xs, dtype=float)
        y_top_raw = np.asarray(tops, dtype=float)
        y_bot_raw = np.asarray(bottoms, dtype=float)

        win = int(cfg["boundary_smoothing_window"])
        win = max(5, min(win, (len(xs_arr) // 2) * 2 - 1))
        if win % 2 == 0:
            win -= 1
        poly = int(cfg["boundary_smoothing_polyorder"])
        poly = max(1, min(poly, win - 1))
        y_top = savgol_filter(y_top_raw, win, poly)
        y_bottom = savgol_filter(y_bot_raw, win, poly)
        h = y_bottom - y_top

        # Relative quadratic sag of the height profile over the central 70% of
        # the page; straight-edged planar pages give ~0, vertical-ruling curved
        # pages (cylinder/general/crease/cone) give clearly positive sag.
        n = len(xs_arr)
        a = int(0.15 * n)
        b = max(a + 3, int(0.85 * n))
        t = np.linspace(-1.0, 1.0, b - a)
        hc = h[a:b]
        if len(hc) >= 3 and float(np.median(hc)) > 0.0:
            quad = np.polyfit(t, hc, 2)
            height_sag = float(abs(quad[0]) / max(quad[2], 1e-6))
            lin = np.polyfit(t, hc, 1)
            height_linear_residual = float(
                np.sqrt(np.mean((hc - np.polyval(lin, t)) ** 2)) / max(np.mean(hc), 1e-6)
            )
        else:
            height_sag = 0.0
            height_linear_residual = 0.0

        top_spline = CubicSpline(xs_arr, y_top, extrapolate=True)
        bottom_spline = CubicSpline(xs_arr, y_bottom, extrapolate=True)
        center_spline = CubicSpline(xs_arr, 0.5 * (y_top + y_bottom), extrapolate=True)

        # x extent: first inside column centre >= x_left; last inside centre <= x_right.
        x_left = float(i_left)
        x_right = float(i_right + 1)
        return BoundaryCurves(
            xs=xs_arr,
            y_top=y_top,
            y_bottom=y_bottom,
            x_left=x_left,
            x_right=x_right,
            background_rgb=(float(bg[0]), float(bg[1]), float(bg[2])),
            height_sag=height_sag,
            height_linear_residual=height_linear_residual,
            smoothing_window=win,
            top_spline=top_spline,
            bottom_spline=bottom_spline,
            center_spline=center_spline,
        )


@dataclass
class CylinderModel:
    """Fitted circular-cylinder perspective projection model."""

    cx: float
    focal: float
    depth: float
    radius: float
    width_flat: float
    height_flat: float
    fit_rms_px: float
    fit_rms_normalized: float
    n_samples: int
    depth_min: float = 0.0
    depth_max: float = 0.0

    def _theta(self, u):
        return (np.asarray(u, dtype=float) - self.width_flat / 2.0) / self.radius

    def image_x(self, u):
        theta = self._theta(u)
        X = self.radius * np.sin(theta)
        Z = self.radius * (1.0 - np.cos(theta))
        return self.cx + self.focal * X / (self.depth + Z)

    def image_height(self, u):
        theta = self._theta(u)
        Z = self.radius * (1.0 - np.cos(theta))
        return self.focal * self.height_flat / (self.depth + Z)

    def diagnostics(self) -> dict:
        return {
            "center_x": float(self.cx),
            "focal": float(self.focal),
            "depth_parameter": float(self.depth),
            "radius": float(self.radius),
            "fit_residual_px": float(self.fit_rms_px),
            "fit_residual_normalized": float(self.fit_rms_normalized),
            "depth_solve_bounds": [float(self.depth_min), float(self.depth_max)],
        }


class CylinderModelFitter:
    """Fits the circular-cylinder perspective model to the boundary curves."""

    def __init__(self, config=None):
        self.settings = GeometrySettings.from_config(config)

    def fit(
        self, curves: BoundaryCurves, width_flat: int, height_flat: int
    ) -> CylinderModel | None:
        """Fit the circular-cylinder perspective model to the boundary curves."""
        cfg = self.settings
        W = float(width_flat)
        H = float(height_flat)
        xs = np.asarray(curves.xs, dtype=float)
        h_obs = curves.y_bottom - curves.y_top
        if len(xs) < 16 or W <= 0 or H <= 0:
            return None

        u_dense = np.linspace(0.0, W, 6001)
        s_dense = u_dense - W / 2.0

        def model_from_params(p):
            cx, focal, depth, radius = p
            theta = s_dense / radius
            X = radius * np.sin(theta)
            Z = radius * (1.0 - np.cos(theta))
            den = depth + Z
            x = cx + focal * X / den
            h = focal * H / den
            return x, h

        w_end = float(cfg["boundary_endpoint_weight"])
        endpoint_target = np.array(
            [curves.x_left, curves.x_right], dtype=float
        )

        def residuals(p):
            x, h = model_from_params(p)
            if not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0.0):
                return np.full(len(xs) + 2, 1e4)
            r = np.interp(xs, x, h) - h_obs
            return np.concatenate([r, w_end * (np.array([x[0], x[-1]]) - endpoint_target)])

        idx_peak = int(np.argmax(h_obs))
        cx0 = float(xs[idx_peak])
        depth_min = float(cfg["depth_solve_min_factor"]) * W
        depth_max = float(cfg["depth_solve_max_factor"]) * W
        f_lo, f_hi = cfg["focal_bounds_factor"]
        r_lo, r_hi = cfg["radius_bounds_factor"]
        depth0 = float(np.clip(2.3 * W, depth_min * 1.01, depth_max * 0.99))
        width_px = max(curves.x_right - curves.x_left, 1.0)
        focal0 = float(
            np.clip((width_px / W) * depth0 * 1.05, float(f_lo) * W * 1.01, float(f_hi) * W * 0.99)
        )
        radius0 = float(np.clip(1.1 * W, float(r_lo) * W * 1.01, float(r_hi) * W * 0.99))
        p0 = np.array([cx0, focal0, depth0, radius0], dtype=float)
        lo = np.array(
            [
                curves.x_left,
                float(f_lo) * W,
                depth_min,
                float(r_lo) * W,
            ]
        )
        hi = np.array(
            [
                curves.x_right,
                float(f_hi) * W,
                depth_max,
                float(r_hi) * W,
            ]
        )
        p0 = np.clip(p0, lo + 1e-9 * np.maximum(np.abs(lo), 1.0), hi - 1e-9 * np.maximum(np.abs(hi), 1.0))

        try:
            result = least_squares(
                residuals,
                p0,
                bounds=(lo, hi),
                xtol=1e-12,
                ftol=1e-12,
                max_nfev=200,
            )
        except (ValueError, np.linalg.LinAlgError):
            return None
        p = result.x
        if not np.all(np.isfinite(p)):
            return None
        x_fit, _ = model_from_params(p)
        if np.any(np.diff(x_fit) <= 0.0):
            return None
        fit_rms = float(np.sqrt(np.mean(result.fun[:-2] ** 2)))
        diagonal = math.hypot(W, H)
        model = CylinderModel(
            cx=float(p[0]),
            focal=float(p[1]),
            depth=float(p[2]),
            radius=float(p[3]),
            width_flat=W,
            height_flat=H,
            fit_rms_px=fit_rms,
            fit_rms_normalized=float(fit_rms / diagonal),
            n_samples=int(len(xs)),
            depth_min=depth_min,
            depth_max=depth_max,
        )
        return model


@dataclass
class UnrollMapping:
    """Flat output coordinates <-> image coordinates for a fitted cylinder."""

    model: CylinderModel
    center_spline: CubicSpline
    top_spline: CubicSpline
    bottom_spline: CubicSpline
    width_out: int
    height_out: int
    _u_lut: np.ndarray = field(repr=False)
    _x_lut: np.ndarray = field(repr=False)

    @classmethod
    def from_model(cls, model: CylinderModel, curves: BoundaryCurves,
                   width_out: int, height_out: int) -> "UnrollMapping":
        u_lut = np.linspace(0.0, model.width_flat, 6001)
        x_lut = model.image_x(u_lut)
        return cls(
            model=model,
            center_spline=curves.center_spline,
            top_spline=curves.top_spline,
            bottom_spline=curves.bottom_spline,
            width_out=int(width_out),
            height_out=int(height_out),
            _u_lut=u_lut,
            _x_lut=x_lut,
        )

    def flat_to_image(self, u, v):
        """Map output flat coordinates (u, v) in [0, W_out] x [0, H_out] to image."""
        u_arr = np.asarray(u, dtype=float)
        v_arr = np.asarray(v, dtype=float)
        x = self.model.image_x(u_arr)
        h = self.model.image_height(u_arr)
        y_center = self.center_spline(x)
        y = y_center + (v_arr / float(self.height_out) - 0.5) * h
        return x, y

    def image_to_flat(self, x, y):
        """Inverse of :meth:`flat_to_image` with linear extrapolation outside."""
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        u = np.interp(x_arr, self._x_lut, self._u_lut)
        x_l, x_r = self._x_lut[0], self._x_lut[-1]
        slope_l = (self._x_lut[1] - self._x_lut[0]) / (
            self._u_lut[1] - self._u_lut[0]
        )
        slope_r = (self._x_lut[-1] - self._x_lut[-2]) / (
            self._u_lut[-1] - self._u_lut[-2]
        )
        u = np.where(x_arr < x_l, self._u_lut[0] + (x_arr - x_l) / slope_l, u)
        u = np.where(x_arr > x_r, self._u_lut[-1] + (x_arr - x_r) / slope_r, u)
        h = self.model.image_height(u)
        y_center = self.center_spline(x_arr)
        v = ((y_arr - y_center) / h + 0.5) * float(self.height_out)
        return u, v

    def remap_maps(self, inset_px: float = 0.5):
        """Return float32 ``(map_x, map_y)`` for a single ``cv2.remap`` call."""
        cols = np.arange(self.width_out, dtype=float) + 0.5
        rows = np.arange(self.height_out, dtype=float) + 0.5
        u = np.broadcast_to(cols[None, :], (self.height_out, self.width_out))
        v = np.broadcast_to(rows[:, None], (self.height_out, self.width_out))
        # Keep samples inside the page pixels so the dark canvas never bleeds
        # into the rectified page border.
        slope_l = (self._x_lut[1] - self._x_lut[0]) / (
            self._u_lut[1] - self._u_lut[0]
        )
        slope_r = (self._x_lut[-1] - self._x_lut[-2]) / (
            self._u_lut[-1] - self._u_lut[-2]
        )
        u_lo = self._u_lut[0] + inset_px / max(slope_l, 1e-9)
        u_hi = self._u_lut[-1] - inset_px / max(slope_r, 1e-9)
        u_clip = np.clip(u, u_lo, u_hi)
        x, y = self.flat_to_image(u_clip, v)
        yt = self.top_spline(x) + inset_px
        yb = self.bottom_spline(x) - inset_px
        y = np.clip(y, yt, yb)
        return (x - 0.5).astype(np.float32), (y - 0.5).astype(np.float32)


@dataclass
class UnrollResult:
    """Result of unrolling one page: rectified image plus invertible mapping."""

    image: np.ndarray
    mapping: UnrollMapping
    model: CylinderModel
    curves: BoundaryCurves
    remap_calls: int = 1

    def flat_to_image(self, u, v):
        return self.mapping.flat_to_image(u, v)

    def image_to_flat(self, x, y):
        return self.mapping.image_to_flat(x, y)


class UnrollInterpolation:
    """OpenCV interpolation flag selected by the unroll configuration."""

    @classmethod
    def flag(cls, config) -> int:
        name = str(GeometrySettings.from_config(config).get("unroll_interpolation", "linear")).lower()
        if name == "cubic":
            return cv2.INTER_CUBIC
        if name == "nearest":
            return cv2.INTER_NEAREST
        return cv2.INTER_LINEAR


class CylinderUnroller:
    """Unrolls a vertical-ruling curved page with the circular-cylinder model."""

    def __init__(self, config=None):
        self.config = config
        self.settings = GeometrySettings.from_config(config)

    def unroll(
        self,
        image,
        cues=None,
        curves: BoundaryCurves | None = None,
        width_out: int | None = None,
        height_out: int | None = None,
    ) -> UnrollResult | None:
        """Unroll a vertical-ruling curved page with the circular-cylinder model.

        Performs exactly one ``cv2.remap`` resampling of the original raster.
        Returns ``None`` when no boundary curves or model fit are available.
        """
        rgb = RgbImage.coerce(image)
        if width_out is None:
            width_out = rgb.shape[1]
        if height_out is None:
            height_out = rgb.shape[0]
        if curves is None:
            curves = BoundaryCurveExtractor(self.config).extract(rgb)
        if curves is None:
            return None
        model = CylinderModelFitter(self.config).fit(curves, width_out, height_out)
        if model is None:
            return None
        mapping = UnrollMapping.from_model(model, curves, width_out, height_out)
        inset = float(self.settings.get("edge_inset_px", 0.5))
        map_x, map_y = mapping.remap_maps(inset_px=inset)
        rectified = cv2.remap(
            rgb,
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


class TruthDeviationEvaluator:
    """Measures geometric deviation of an unrolled frame from a synth truth field."""

    @classmethod
    def evaluate(cls, result: UnrollResult, truth_page: dict) -> dict | None:
        """Geometric deviation of the unrolled frame from a synth truth field.

        Truth source grid points ``(u, v)`` are mapped through the truth
        deformation field to image positions; those image positions are mapped
        back through the rectifier's inverse mapping to flat coordinates.  The
        result is the RMS Euclidean error against the true source coordinates
        (scaled to the output raster frame), normalised by the output page
        diagonal.  Also reports the worst error and the relative error of
        along-ruling distances (isometric arc length preservation).
        """
        field = truth_page.get("deformation_field") if isinstance(truth_page, dict) else None
        if not isinstance(field, dict):
            return None
        try:
            gu = np.asarray(field["grid_u"], dtype=float)
            gv = np.asarray(field["grid_v"], dtype=float)
            gx = np.asarray(field["grid_x"], dtype=float)
            gy = np.asarray(field["grid_y"], dtype=float)
        except (KeyError, TypeError, ValueError):
            return None
        if gx.shape != (len(gv), len(gu)) or gy.shape != gx.shape:
            return None
        truth_w = float(truth_page.get("width_px") or result.mapping.width_out)
        truth_h = float(truth_page.get("height_px") or result.mapping.height_out)
        U_true, V_true = np.meshgrid(gu, gv)
        expected_u = U_true * (result.mapping.width_out / truth_w)
        expected_v = V_true * (result.mapping.height_out / truth_h)
        found_u, found_v = result.image_to_flat(gx, gy)
        du = found_u - expected_u
        dv = found_v - expected_v
        err = np.hypot(du, dv)
        diagonal = math.hypot(result.mapping.width_out, result.mapping.height_out)
        rms_px = float(np.sqrt(np.mean(err ** 2)))
        # Along-ruling arc length preservation: vertical grid columns are rulings.
        ruling_rel = []
        if gv.shape[0] >= 2:
            target = np.diff(gv) * (result.mapping.height_out / truth_h)
            for col in range(len(gu)):
                seg = np.hypot(
                    np.diff(found_u[:, col]), np.diff(found_v[:, col])
                )
                denom = np.maximum(np.abs(target), 1e-9)
                ruling_rel.extend((np.abs(seg - target) / denom).tolist())
        return {
            "rms_px": rms_px,
            "max_px": float(err.max()),
            "du_rms_px": float(np.sqrt(np.mean(du ** 2))),
            "dv_rms_px": float(np.sqrt(np.mean(dv ** 2))),
            "normalized": float(rms_px / diagonal),
            "diagonal_px": float(diagonal),
            "points": int(err.size),
            "ruling_arc_length_max_rel_error": (
                float(max(ruling_rel)) if ruling_rel else None
            ),
        }
