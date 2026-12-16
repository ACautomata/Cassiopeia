"""Composable restoration plan: ordered geometry and photometric operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GeometryOp:
    """One geometry operation (currently a 3x3 homography in array coordinates)."""

    kind: str
    matrix: tuple[tuple[float, float, float], ...]

    @classmethod
    def homography(cls, matrix) -> "GeometryOp":
        arr = np.asarray(matrix, dtype=float)
        if arr.shape != (3, 3):
            raise ValueError(f"homography must be 3x3, got {arr.shape}")
        return cls(kind="homography", matrix=tuple(tuple(float(v) for v in row) for row in arr))

    def as_matrix(self) -> np.ndarray:
        return np.asarray(self.matrix, dtype=float)

    def describe(self) -> dict:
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
