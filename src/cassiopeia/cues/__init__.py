"""Shape cues (T4): backend registry + classical CV implementation."""

from cassiopeia.cues.base import (
    CueBackend,
    CueResult,
    UnknownBackendError,
    available_backends,
    get_backend,
    register_backend,
    resolve_backend_name,
)
from cassiopeia.cues.classical import ClassicalBackend
from cassiopeia.cues.quality import features_from_cues, score_quality

register_backend("classical", ClassicalBackend)

__all__ = [
    "ClassicalBackend",
    "CueBackend",
    "CueResult",
    "UnknownBackendError",
    "available_backends",
    "features_from_cues",
    "get_backend",
    "register_backend",
    "resolve_backend_name",
    "score_quality",
]
