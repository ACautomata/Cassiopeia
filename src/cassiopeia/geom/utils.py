"""Shared geometry helpers: image normalisation and dark-canvas thresholds."""

from __future__ import annotations

import numpy as np

DARK_CANVAS_DEFAULTS = {
    "dark_canvas_max_mean": 100.0,
    "dark_canvas_border_uniformity_min": 0.5,
    "dark_canvas_background_tolerance": 25.0,
}


class RgbImage:
    """Coercion of arbitrary image arrays into contiguous RGB uint8 rasters."""

    @classmethod
    def coerce(cls, image) -> np.ndarray:
        """Coerce an image array to a contiguous RGB uint8 array."""
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] > 3:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)


class DarkCanvasThresholds:
    """Merged dark-canvas detection thresholds from the ``[geometry]`` section."""

    @classmethod
    def from_config(cls, config=None) -> dict:
        """Merged dark-canvas detection thresholds from ``[geometry]``.

        All geometry/cue modules share these configurable keys so dark-canvas
        detection behaves identically across components.
        """
        merged = dict(DARK_CANVAS_DEFAULTS)
        if isinstance(config, dict):
            section = config.get("geometry")
            if isinstance(section, dict):
                for key in merged:
                    if key in section:
                        merged[key] = section[key]
        return merged
