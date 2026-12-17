"""Adapter boundary for crease geometry ops stored in a restoration plan.

The inner plan stores a crease rectification as a serializable ``GeometryOp``
of kind ``"crease"``. This adapter builds that op from a fitted Cassiopeia
crease model (a ``GeneralModel`` plus the crease column and block split) and
reconstructs the output->input sampling map when rendering: left and right
blocks are sampled with the same flat arc-length frame split at the crease,
matching ``cassiopeia.geom.crease.rectify_crease_blocks``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.interpolate import CubicSpline

from cassiopeia.geom.models import GeneralModel
from pyxis.adapters.curves import BoundaryCurveSplines
from pyxis.adapters.unroll import UnrollSampling
from pyxis.core.plan import GeometryOp, RestorationPlan


class CreaseOpBuilder:
    """Serialize a fitted crease model and block split into a plan op."""

    def build(
        self,
        model: GeneralModel,
        crease_x: float,
        u_split: float,
        width_out: int,
        height_out: int,
        inset_px: float = 0.5,
    ) -> GeometryOp:
        x_grid = np.asarray(model.x_grid, dtype=float)
        params = {
            "width_out": int(width_out),
            "height_out": int(height_out),
            "inset_px": float(inset_px),
            "x_grid": x_grid,
            "u_curve": np.asarray(model.u_curve, dtype=float),
            "height_vals": np.asarray(model.height_spline(x_grid), dtype=float),
            "x_left": float(model.x_left),
            "x_right": float(model.x_right),
            "center_x": float(model.center_x),
            "depth_scale": float(model.depth_scale),
            "top_xs": np.asarray(model.top_spline.x, dtype=float),
            "top_vals": np.asarray(model.top_spline(model.top_spline.x), dtype=float),
            "bottom_vals": np.asarray(
                model.bottom_spline(model.top_spline.x), dtype=float
            ),
            "crease_x": float(crease_x),
            "u_split": float(u_split),
            "w_left": int(round(float(u_split))),
        }
        return GeometryOp.crease(params)


class CreaseSampling:
    """Output->input sampling map for a crease plan op (block-split stitch)."""

    def __init__(self, params: dict):
        xs = np.asarray(params["top_xs"], dtype=float)
        curves = BoundaryCurveSplines(xs, params["top_vals"], params["bottom_vals"])
        self.model = GeneralModel(
            x_grid=np.asarray(params["x_grid"], dtype=float),
            u_curve=np.asarray(params["u_curve"], dtype=float),
            x_left=float(params["x_left"]),
            x_right=float(params["x_right"]),
            center_spline=curves.center_spline,
            height_spline=CubicSpline(
                np.asarray(params["x_grid"], dtype=float),
                np.asarray(params["height_vals"], dtype=float),
                extrapolate=True,
            ),
            top_spline=curves.top_spline,
            bottom_spline=curves.bottom_spline,
            width_out=int(params["width_out"]),
            height_out=int(params["height_out"]),
            depth_scale=float(params["depth_scale"]),
            center_x=float(params["center_x"]),
        )
        self.width_out = int(params["width_out"])
        self.height_out = int(params["height_out"])
        self.inset = max(0.0, float(params["inset_px"]))
        self.crease_x = float(params["crease_x"])
        self.w_left = int(params["w_left"])

    def index_map(self, map_x, map_y):
        col = np.asarray(map_x, dtype=float)
        row = np.asarray(map_y, dtype=float)
        u = col + 0.5
        v = row + 0.5
        x, y = self.model.flat_to_image(u, v)
        left = col < float(self.w_left)
        x_left = np.clip(
            x, float(self.model.x_left) + self.inset, self.crease_x - self.inset
        )
        x_right = np.clip(
            x, self.crease_x + self.inset, float(self.model.x_right) - self.inset
        )
        x = np.where(left, x_left, x_right)
        y_top = self.model.top_spline(x) + self.inset
        y_bot = self.model.bottom_spline(x) - self.inset
        y = np.clip(y, y_top, y_bot)
        return x - 0.5, y - 0.5

    @classmethod
    def from_op(cls, op: GeometryOp) -> "CreaseSampling":
        return cls(op.params_dict())

    @classmethod
    def params_valid(cls, op: GeometryOp) -> bool:
        """Check that a crease op defines a finite, non-folding sampling map."""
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
        if np.any(np.diff(sx, axis=1) < -1e-3):
            return False
        return True


class CurveFrameTransform:
    """Map boundary curves from the original frame into the current plan frame."""

    @staticmethod
    def apply_homography_forward(matrix: np.ndarray, x, y):
        x_arr = np.asarray(x, dtype=float) - 0.5
        y_arr = np.asarray(y, dtype=float) - 0.5
        den = matrix[2, 0] * x_arr + matrix[2, 1] * y_arr + matrix[2, 2]
        den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        u = (matrix[0, 0] * x_arr + matrix[0, 1] * y_arr + matrix[0, 2]) / den + 0.5
        v = (matrix[1, 0] * x_arr + matrix[1, 1] * y_arr + matrix[1, 2]) / den + 0.5
        return u, v

    def map_forward(self, curves, plan: RestorationPlan):
        """Return curves with splines in the current rendered-page frame.

        Returns ``None`` when the plan contains an op without a forward map or
        the mapped curves are degenerate.
        """
        xs = np.asarray(curves.xs, dtype=float)
        y_top = np.asarray(curves.y_top, dtype=float)
        y_bottom = np.asarray(curves.y_bottom, dtype=float)
        for op in plan.geometry_ops():
            if op.kind == "homography":
                matrix = op.as_matrix()
                xs_new, y_top = self.apply_homography_forward(matrix, xs, y_top)
                _, y_bottom = self.apply_homography_forward(matrix, xs, y_bottom)
                xs = xs_new
            elif op.kind == "unroll":
                sampling = UnrollSampling.from_op(op)
                if not hasattr(sampling, "forward_map"):
                    return None
                xs_new, y_top = sampling.forward_map(xs, y_top)
                _, y_bottom = sampling.forward_map(xs, y_bottom)
                xs = xs_new
            else:
                return None
        if not (
            np.all(np.isfinite(xs))
            and np.all(np.isfinite(y_top))
            and np.all(np.isfinite(y_bottom))
        ):
            return None
        order = np.argsort(xs)
        xs = xs[order]
        y_top = y_top[order]
        y_bottom = y_bottom[order]
        if len(xs) < 16 or float(xs[-1] - xs[0]) < 16.0:
            return None
        # Drop duplicate x samples so the splines stay well-defined.
        keep = np.concatenate([[True], np.diff(xs) > 1e-6])
        xs, y_top, y_bottom = xs[keep], y_top[keep], y_bottom[keep]
        if len(xs) < 16:
            return None
        splines = BoundaryCurveSplines(xs, y_top, y_bottom)
        return SimpleNamespace(
            xs=xs,
            y_top=y_top,
            y_bottom=y_bottom,
            x_left=float(xs[0]),
            x_right=float(xs[-1]),
            background_rgb=getattr(curves, "background_rgb", None),
            height_sag=0.0,
            height_linear_residual=0.0,
            smoothing_window=0,
            top_spline=splines.top_spline,
            bottom_spline=splines.bottom_spline,
            center_spline=splines.center_spline,
        )
