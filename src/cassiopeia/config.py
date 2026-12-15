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
    # Shape cues (T4). Appended after earlier sections to minimise merge conflicts.
    "cues": {
        "backend": "classical",
        "min_text_lines": 3,
        "min_text_coverage": 0.02,
        "ink_background_diff": 40,
        "line_dilate_width_frac": 0.035,
        "line_dilate_height_frac": 0.012,
        "line_min_width_frac": 0.15,
        "line_min_area": 30,
        "line_max_height_frac": 0.16,
        "line_min_letter_area": 8,
        "line_bin_points": 9,
        "vertical_stroke_length_frac": 0.018,
        "vertical_stroke_max_angle_deg": 35.0,
        "vertical_stroke_max_width_frac": 0.05,
        "curvature_sign_eps": 0.03,
        "ridge_enabled": False,
    },
    # Quality score weights (T4).
    "quality": {
        "weight_text_straightness": 0.4,
        "weight_horizontalness": 0.15,
        "weight_vertical_stroke": 0.2,
        "weight_boundary": 0.25,
        "residual_scale": 0.01,
        "horizontal_scale_deg": 10.0,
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
