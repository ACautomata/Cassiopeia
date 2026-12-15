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
    # Cylindrical isometric unrolling (T5). Appended at the end to minimise
    # merge conflicts with parallel geometry tickets.
    "geometry": {
        "isometric_tolerance": 0.002,
        "curved_curvature_threshold": 0.03,
        "boundary_curvature_threshold": 0.005,
        "boundary_smoothing_window": 41,
        "boundary_smoothing_polyorder": 4,
        "boundary_background_diff": 40.0,
        "boundary_min_area_fraction": 0.1,
        "boundary_min_column_fill_fraction": 0.3,
        "boundary_endpoint_weight": 5.0,
        "depth_solve_min_factor": 0.1,
        "depth_solve_max_factor": 50.0,
        "focal_bounds_factor": [0.05, 50.0],
        "radius_bounds_factor": [0.1, 100.0],
        "unroll_interpolation": "linear",
        "edge_inset_px": 0.5,
        "dark_canvas_max_mean": 100.0,
        "dark_canvas_border_uniformity_min": 0.5,
        "dark_canvas_background_tolerance": 25.0,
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
