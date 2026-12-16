"""Shape cues (T4): backend registry + classical CV implementation."""

from cassiopeia.cues.base import (
    CueBackend,
    CueBackendRegistry,
    CueResult,
    UnknownBackendError,
)
from cassiopeia.cues.classical import ClassicalBackend
from cassiopeia.cues.quality import CueFeatureView, RectificationQuality

CueBackendRegistry.register("classical", ClassicalBackend)

__all__ = [
    "ClassicalBackend",
    "CueBackend",
    "CueBackendRegistry",
    "CueFeatureView",
    "CueResult",
    "RectificationQuality",
    "UnknownBackendError",
]
