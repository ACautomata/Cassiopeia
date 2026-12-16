"""Composable restoration plan: ordered geometry and photometric operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GeometryOp:
    """One geometry operation in array coordinates.

    ``kind == "homography"`` stores a 3x3 projective matrix. ``kind ==
    "unroll"`` stores a serializable curved-surface unroll mapping in
    ``params`` (model name plus fitted parameters and boundary samples).
    """

    kind: str
    matrix: tuple[tuple[float, float, float], ...]
    params: tuple[tuple[str, Any], ...] = ()

    @classmethod
    def homography(cls, matrix) -> "GeometryOp":
        arr = np.asarray(matrix, dtype=float)
        if arr.shape != (3, 3):
            raise ValueError(f"homography must be 3x3, got {arr.shape}")
        return cls(kind="homography", matrix=tuple(tuple(float(v) for v in row) for row in arr))

    @classmethod
    def unroll(cls, model_name: str, params: dict) -> "GeometryOp":
        items = [("model", str(model_name))]
        for key in sorted(params):
            value = params[key]
            if isinstance(value, (int, float, np.integer, np.floating)):
                item = float(value)
            else:
                item = tuple(float(v) for v in np.asarray(value, dtype=float).ravel())
            items.append((str(key), item))
        identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        return cls(kind="unroll", matrix=identity, params=tuple(items))

    @classmethod
    def crease(cls, params: dict) -> "GeometryOp":
        items = []
        for key in sorted(params):
            value = params[key]
            if isinstance(value, (int, float, np.integer, np.floating)):
                item = float(value)
            else:
                item = tuple(float(v) for v in np.asarray(value, dtype=float).ravel())
            items.append((str(key), item))
        identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        return cls(kind="crease", matrix=identity, params=tuple(items))

    def as_matrix(self) -> np.ndarray:
        return np.asarray(self.matrix, dtype=float)

    def params_dict(self) -> dict:
        return dict(self.params)

    def describe(self) -> dict:
        if self.kind == "unroll":
            return {"kind": self.kind, "model": self.params_dict().get("model")}
        if self.kind == "crease":
            params = self.params_dict()
            return {
                "kind": self.kind,
                "crease_x": params.get("crease_x"),
                "u_split": params.get("u_split"),
            }
        return {"kind": self.kind}


@dataclass(frozen=True)
class PhotometricOp:
    """One photometric operation (parameters are op-specific)."""

    kind: str
    params: tuple[tuple[str, Any], ...] = ()

    def params_dict(self) -> dict:
        return dict(self.params)

    def describe(self) -> dict:
        return {"kind": self.kind, "params": self.params_dict()}


@dataclass(frozen=True)
class RestorationPlan:
    """Ordered, immutable list of restoration operations applied to the original page."""

    ops: tuple = ()

    def append(self, op) -> "RestorationPlan":
        return RestorationPlan(ops=self.ops + (op,))

    def geometry_ops(self) -> tuple[GeometryOp, ...]:
        return tuple(op for op in self.ops if isinstance(op, GeometryOp))

    def has_geometry(self) -> bool:
        return any(isinstance(op, GeometryOp) for op in self.ops)

    def has_photometric(self) -> bool:
        return any(isinstance(op, PhotometricOp) for op in self.ops)

    def describe(self) -> tuple[dict, ...]:
        return tuple(op.describe() for op in self.ops)
