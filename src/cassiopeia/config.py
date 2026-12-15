"""Built-in configuration defaults and TOML config loading."""

from __future__ import annotations

import copy
import tomllib
from pathlib import Path

DEFAULT_CONFIG = {
    "pdf": {
        "min_dpi": 150.0,
        "min_page_coverage": 0.5,
    },
    "boundary": {
        "border_ring_px": 4,
        "background_tolerance": 24,
        "border_uniformity_min": 0.85,
        "min_foreground_brightness_delta": 20.0,
        "min_page_area_fraction": 0.15,
        "max_page_area_fraction": 0.97,
        "min_convexity": 0.9,
        "quad_eps_start": 0.001,
        "quad_eps_end": 0.05,
        "quad_eps_steps": 60,
        "side_fit_band_px": 3.0,
        "side_fit_corner_fraction": 0.12,
        "edge_offset_px": 0.5,
        "max_quad_residual": 0.03,
    },
    "geometry": {
        "interpolation": "linear",
        "min_rectangularity": 0.9,
        "rectangularity_residual_scale": 0.05,
    },
}


def _deep_merge(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def load_config(path=None):
    """Return the built-in defaults merged with the TOML file at `path`, if any."""
    config = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None:
        with Path(path).open("rb") as fh:
            user_config = tomllib.load(fh)
        _deep_merge(config, user_config)
    return config
