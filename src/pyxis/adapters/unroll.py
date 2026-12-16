"""Adapter boundary for curved-unroll geometry ops stored in a restoration plan.

The inner plan stores a curved unroll as a serializable ``GeometryOp`` of kind
``"unroll"``. This adapter builds that op from a fitted Cassiopeia surface
model and reconstructs the output->input sampling map when rendering.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from cassiopeia.geom.models import ConeModel, GeneralModel
from cassiopeia.geom.unroll import CylinderModel
from pyxis.adapters.curves import BoundaryCurveSplines
from pyxis.core.plan import GeometryOp


class UnrollOpBuilder:
    """Serialize a fitted surface model and boundary curves into a plan op."""

    def build(
        self,
        model_name: str,
        model,
        curves,
        width_out: int,
        height_out: int,
        inset_px: float = 0.5,
    ) -> GeometryOp:
        params = {
            "width_out": int(width_out),
            "height_out": int(height_out),
            "inset_px": float(inset_px),
        }
        if model_name == "cylinder":
            params.update(
                {
                    "cx": float(model.cx),
                    "focal": float(model.focal),
                    "depth": float(model.depth),
                    "radius": float(model.radius),
                    "width_flat": float(model.width_flat),
                    "height_flat": float(model.height_flat),
                    "xs": np.asarray(curves.xs, dtype=float),
                    "y_top": np.asarray(curves.y_top, dtype=float),
                    "y_bottom": np.asarray(curves.y_bottom, dtype=float),
                }
            )
        elif model_name == "cone":
            params.update(
                {
                    "apex_img_x": float(model.apex_img_x),
                    "apex_img_y": float(model.apex_img_y),
                    "sin_alpha": float(model.sin_alpha),
                    "apex_flat_x": float(model.apex_flat_x),
                    "apex_flat_y": float(model.apex_flat_y),
                    "k": float(model.k),
                }
            )
        elif model_name == "general_developable":
            x_grid = np.asarray(model.x_grid, dtype=float)
            params.update(
                {
                    "x_grid": x_grid,
                    "u_curve": np.asarray(model.u_curve, dtype=float),
                    "height_vals": np.asarray(model.height_spline(x_grid), dtype=float),
                    "xs": np.asarray(curves.xs, dtype=float),
                    "y_top": np.asarray(curves.y_top, dtype=float),
                    "y_bottom": np.asarray(curves.y_bottom, dtype=float),
                    "x_left": float(model.x_left),
                    "x_right": float(model.x_right),
                    "center_x": float(model.center_x),
                    "depth_scale": float(model.depth_scale),
                }
            )
        else:
            raise ValueError(f"unknown surface model {model_name!r}")
        return GeometryOp.unroll(model_name, params)


class CylinderSampling:
    """Output->input sampling map for a cylinder unroll op."""

    def __init__(self, params: dict):
        self.model = CylinderModel(
            cx=params["cx"],
            focal=params["focal"],
            depth=params["depth"],
            radius=params["radius"],
            width_flat=params["width_flat"],
            height_flat=params["height_flat"],
            fit_rms_px=0.0,
            fit_rms_normalized=0.0,
            n_samples=0,
        )
        curves = BoundaryCurveSplines(
            params["xs"], params["y_top"], params["y_bottom"]
        )
        self.center_spline = curves.center_spline
        self.top_spline = curves.top_spline
        self.bottom_spline = curves.bottom_spline
        self.width_out = int(params["width_out"])
        self.height_out = int(params["height_out"])
        self.inset = float(params["inset_px"])
        self._u_lut = np.linspace(0.0, self.model.width_flat, 6001)
        self._x_lut = self.model.image_x(self._u_lut)

    def index_map(self, map_x, map_y):
        u = np.asarray(map_x, dtype=float) + 0.5
        v = np.asarray(map_y, dtype=float) + 0.5
        slope_l = (self._x_lut[1] - self._x_lut[0]) / (
            self._u_lut[1] - self._u_lut[0]
        )
        slope_r = (self._x_lut[-1] - self._x_lut[-2]) / (
            self._u_lut[-1] - self._u_lut[-2]
        )
        u_lo = self._u_lut[0] + self.inset / max(slope_l, 1e-9)
        u_hi = self._u_lut[-1] - self.inset / max(slope_r, 1e-9)
        u_clip = np.clip(u, u_lo, u_hi)
        x = self.model.image_x(u_clip)
        h = self.model.image_height(u_clip)
        y_center = self.center_spline(x)
        y = y_center + (v / float(self.height_out) - 0.5) * h
        yt = self.top_spline(x) + self.inset
        yb = self.bottom_spline(x) - self.inset
        y = np.clip(y, yt, yb)
        return x - 0.5, y - 0.5

    def forward_map(self, x, y):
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


class ConeSampling:
    """Output->input sampling map for a cone unroll op."""

    def __init__(self, params: dict):
        self.model = ConeModel(
            apex_img_x=params["apex_img_x"],
            apex_img_y=params["apex_img_y"],
            sin_alpha=params["sin_alpha"],
            apex_flat_x=params["apex_flat_x"],
            apex_flat_y=params["apex_flat_y"],
            k=params["k"],
            width_out=int(params["width_out"]),
            height_out=int(params["height_out"]),
            fit_rms_normalized=0.0,
        )
        self.width_out = int(params["width_out"])
        self.height_out = int(params["height_out"])
        self.inset = max(0.0, float(params["inset_px"]))

    def index_map(self, map_x, map_y):
        u = np.asarray(map_x, dtype=float) + 0.5
        v = np.asarray(map_y, dtype=float) + 0.5
        u_clip = np.clip(u, self.inset, float(self.width_out) - self.inset)
        v_clip = np.clip(v, self.inset, float(self.height_out) - self.inset)
        x, y = self.model.flat_to_image(u_clip, v_clip)
        return x - 0.5, y - 0.5

    def forward_map(self, x, y):
        return self.model.image_to_flat(
            np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        )


class GeneralDevelopableSampling:
    """Output->input sampling map for a general developable unroll op."""

    def __init__(self, params: dict):
        x_grid = np.asarray(params["x_grid"], dtype=float)
        curves = BoundaryCurveSplines(
            params["xs"], params["y_top"], params["y_bottom"]
        )
        self.model = GeneralModel(
            x_grid=x_grid,
            u_curve=np.asarray(params["u_curve"], dtype=float),
            x_left=params["x_left"],
            x_right=params["x_right"],
            center_spline=curves.center_spline,
            height_spline=CubicSpline(
                x_grid, np.asarray(params["height_vals"], dtype=float), extrapolate=True
            ),
            top_spline=curves.top_spline,
            bottom_spline=curves.bottom_spline,
            width_out=int(params["width_out"]),
            height_out=int(params["height_out"]),
            depth_scale=params["depth_scale"],
            center_x=params["center_x"],
        )
        self.width_out = int(params["width_out"])
        self.height_out = int(params["height_out"])
        self.inset = max(0.0, float(params["inset_px"]))

    def index_map(self, map_x, map_y):
        u = np.asarray(map_x, dtype=float) + 0.5
        v = np.asarray(map_y, dtype=float) + 0.5
        u_clip = np.clip(u, self.inset, float(self.width_out) - self.inset)
        v_clip = np.clip(v, self.inset, float(self.height_out) - self.inset)
        x, y = self.model.flat_to_image(u_clip, v_clip)
        x = np.clip(x, self.model.x_left + self.inset, self.model.x_right - self.inset)
        y_top = self.model.top_spline(x) + self.inset
        y_bot = self.model.bottom_spline(x) - self.inset
        y = np.clip(y, y_top, y_bot)
        return x - 0.5, y - 0.5

    def forward_map(self, x, y):
        return self.model.image_to_flat(
            np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        )


class UnrollSampling:
    """Reconstruct and validate output->input sampling maps for unroll ops."""

    @staticmethod
    def from_op(op: GeometryOp):
        params = op.params_dict()
        model_name = params.get("model")
        if model_name == "cylinder":
            return CylinderSampling(params)
        if model_name == "cone":
            return ConeSampling(params)
        if model_name == "general_developable":
            return GeneralDevelopableSampling(params)
        raise ValueError(f"unknown unroll model {model_name!r}")

    @classmethod
    def params_valid(cls, op: GeometryOp) -> bool:
        """Check that an unroll op defines a finite, non-folding sampling map."""
        try:
            sampling = cls.from_op(op)
        except Exception:
            return False
        width = int(op.params_dict()["width_out"])
        height = int(op.params_dict()["height_out"])
        if width <= 0 or height <= 0:
            return False
        cols = np.linspace(0.0, width - 1.0, 32)
        rows = np.linspace(0.0, height - 1.0, 32)
        map_x, map_y = np.meshgrid(cols, rows)
        try:
            sx, sy = sampling.index_map(map_x, map_y)
        except Exception:
            return False
        if not (np.all(np.isfinite(sx)) and np.all(np.isfinite(sy))):
            return False
        # Horizontal ordering must not fold: along each row, sampling x should be
        # non-decreasing (allowing tiny numerical slack).
        if np.any(np.diff(sx, axis=1) < -1e-3):
            return False
        return True
