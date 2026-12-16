"""Remaining restoration degradation model shared by tools and rewards."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RemainingDegradation:
    """Estimated remaining restoration error, split into interpretable parts.

    ``geometry`` and ``photometric`` are remaining error magnitudes; ``content``
    is a content-preservation penalty (higher means more content damage). All
    components are non-negative and lower is better.
    """

    geometry: float = 0.0
    photometric: float = 0.0
    content: float = 0.0

    @property
    def total(self) -> float:
        return float(self.geometry + self.photometric + self.content)

    def improved_over(self, other: "RemainingDegradation", min_delta: float = 1e-6) -> bool:
        return self.total < other.total - float(min_delta)

    def as_dict(self) -> dict:
        return {
            "geometry": float(self.geometry),
            "photometric": float(self.photometric),
            "content": float(self.content),
            "total": self.total,
        }
