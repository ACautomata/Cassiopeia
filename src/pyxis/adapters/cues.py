"""Outer adapter: shape-cue extraction shared by degradation and crease tools."""

from __future__ import annotations

import numpy as np

from cassiopeia.cues import CueBackendRegistry, CueResult


class CueExtractor:
    """Extract Cassiopeia shape cues from an RGB page with a cached backend."""

    def __init__(self, config=None):
        self.config = config
        self._backend = None

    def extract(self, page_rgb: np.ndarray) -> CueResult:
        if self._backend is None:
            self._backend = CueBackendRegistry.get(cfg=self.config)
        bgr = np.ascontiguousarray(np.asarray(page_rgb)[:, :, :3][:, :, ::-1])
        try:
            return self._backend.extract(bgr, self.config)
        except Exception:
            return CueResult(backend=getattr(self._backend, "name", "unknown"))
