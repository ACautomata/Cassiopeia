"""Shape-cue backend interface, result type and registry (T4).

A cue backend turns a BGR image (deformed input page or rectified output page)
into a :class:`CueResult`: page boundary metrics, text-line baselines and
curvature statistics, vertical strokes, and a cue sufficiency verdict.

The default backend is ``"classical"`` (classical CV only).  Deep-detector
backends can be plugged in through :meth:`CueBackendRegistry.register` without
changing the classifier or pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class UnknownBackendError(ValueError):
    """Raised when a configured cue backend name is not registered."""


@dataclass
class CueResult:
    """Output of a cue backend for one image."""

    backend: str = "classical"
    # Page boundary (quad corners ordered TL, TR, BR, BL in pixel coords).
    boundary_found: bool = False
    boundary_quad: list[list[float]] | None = None
    boundary_quad_residual: float | None = None
    boundary_rectangularity: float | None = None
    # Text lines: each entry has "points" (baseline polyline), "curvature",
    # "residual", "slope_angle_deg", "x_range", "y".
    text_lines: list[dict[str, Any]] = field(default_factory=list)
    text_line_count: int = 0
    coverage: float = 0.0
    curvature_mean: float = 0.0
    curvature_abs_mean: float = 0.0
    curvature_sign_consistency: float = 0.0
    text_line_residual: float | None = None
    horizontal_slope_mean_deg: float | None = None
    # Vertical strokes: each entry has "segment", "direction", "angle_deg",
    # "length", "straightness".
    vertical_strokes: list[dict[str, Any]] = field(default_factory=list)
    vertical_stroke_count: int = 0
    vertical_stroke_straightness: float = 0.0
    vertical_stroke_mean_angle_deg: float | None = None
    # Internal linear ridges (candidate creases); T8 fills this in.
    ridges: list[dict[str, Any]] = field(default_factory=list)
    cue_sufficiency: bool = False

    def shape_cues_used(self) -> list[str]:
        used: list[str] = []
        if self.text_line_count > 0:
            used.append("text_lines")
        if self.vertical_stroke_count > 0:
            used.append("vertical_strokes")
        if self.boundary_found:
            used.append("page_boundary")
        if self.ridges:
            used.append("ridges")
        return used

    def summary(self) -> dict[str, Any]:
        """JSON-safe summary for the per-page log (no image-sized payloads)."""
        return {
            "backend": self.backend,
            "text_line_count": int(self.text_line_count),
            "coverage": float(self.coverage),
            "curvature_mean": float(self.curvature_mean),
            "curvature_abs_mean": float(self.curvature_abs_mean),
            "curvature_sign_consistency": float(self.curvature_sign_consistency),
            "text_line_residual": self._json_float(self.text_line_residual),
            "horizontal_slope_mean_deg": self._json_float(
                self.horizontal_slope_mean_deg
            ),
            "vertical_stroke_count": int(self.vertical_stroke_count),
            "vertical_stroke_straightness": float(self.vertical_stroke_straightness),
            "vertical_stroke_mean_angle_deg": self._json_float(
                self.vertical_stroke_mean_angle_deg
            ),
            "boundary_found": bool(self.boundary_found),
            "boundary_quad_residual": self._json_float(self.boundary_quad_residual),
            "boundary_rectangularity": self._json_float(self.boundary_rectangularity),
            "ridge_count": len(self.ridges),
            "line_curvatures": [float(line["curvature"]) for line in self.text_lines],
            "line_residuals": [
                float(line["residual"])
                for line in self.text_lines
                if line.get("residual") is not None
            ],
            "shape_cues_used": self.shape_cues_used(),
            "cue_sufficiency": bool(self.cue_sufficiency),
        }

    @staticmethod
    def _json_float(value):
        if value is None:
            return None
        value = float(value)
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return value


class CueBackend(ABC):
    """Interface implemented by every cue extraction backend."""

    name: str = ""

    @abstractmethod
    def extract(self, image_bgr, cfg=None) -> CueResult:
        """Extract shape cues from a BGR uint8 image using config ``cfg``."""


class CueBackendRegistry:
    """Registry of cue backends selectable by configured name."""

    _backends: dict[str, Any] = {}

    @classmethod
    def register(cls, name: str, backend) -> None:
        """Register a cue backend under ``name``.

        ``backend`` may be a :class:`CueBackend` instance, a subclass, or a
        zero-argument callable returning a backend instance.
        """
        if not isinstance(name, str) or not name:
            raise ValueError("cue backend name must be a non-empty string")
        cls._backends[name] = backend

    @classmethod
    def available(cls) -> list[str]:
        return sorted(cls._backends)

    @classmethod
    def resolve_name(cls, cfg=None) -> str:
        if cfg is not None:
            cues_cfg = cfg.get("cues") if isinstance(cfg, dict) else None
            if isinstance(cues_cfg, dict) and cues_cfg.get("backend"):
                return str(cues_cfg["backend"])
        return "classical"

    @classmethod
    def get(cls, name: str | None = None, cfg=None) -> CueBackend:
        """Return a cue backend by name (or the configured default)."""
        if name is None:
            name = cls.resolve_name(cfg)
        if name not in cls._backends:
            raise UnknownBackendError(
                f"unknown cues backend {name!r}; available: {', '.join(cls.available())}"
            )
        backend = cls._backends[name]
        if isinstance(backend, type):
            backend = backend()
        elif not hasattr(backend, "extract") and callable(backend):
            backend = backend()
        if not hasattr(backend, "extract"):
            raise UnknownBackendError(
                f"cues backend {name!r} does not implement extract()"
            )
        return backend
