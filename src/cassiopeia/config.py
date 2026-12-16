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
    "photometric": {
        "enabled": True,
        "color_saturation_mean_threshold": 20.0,
        "color_saturation_pixel_threshold": 40,
        "color_saturation_fraction_threshold": 0.02,
        "background_kernel": 41,
        "background_blur_sigma": 15.0,
        "contrast_low_percentile": 0.5,
        "contrast_high_percentile": 99.5,
        "showthrough_start": 0.80,
        "showthrough_strength": 0.6,
        "denoise": True,
        "denoise_median_ksize": 3,
        "region_block_size": 16,
        "region_paper_margin_frac": 0.02,
        "region_min_nonpaper_fraction": 0.7,
        "region_max_paper_fraction": 0.1,
        "region_min_std": 1.0,
        "region_max_std": 60.0,
        "region_max_range": 140.0,
        "region_corner_patch": 4,
        "region_background_tolerance": 2.0,
        "region_grow_max_paper_fraction": 0.85,
        "region_grow_min_nonpaper_fraction": 0.15,
        "region_grow_iterations": 3,
        "region_dilate_px": 2,
        "region_min_area_frac": 0.02,
        "adaptive_threshold_block_size": 31,
        "adaptive_threshold_c": 10.0,
        "demoire_strength": 1.0,
        "demoire_low_freq_frac": 0.08,
        "demoire_notch_count": 4,
        "demoire_notch_sigma_frac": 0.01,
        "demoire_bilateral_d": 3,
        "demoire_bilateral_sigma_color": 25.0,
        "demoire_bilateral_sigma_space": 3.0,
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
    },
    # Quality score weights (T4).
    "quality": {
        "weight_text_straightness": 0.4,
        "weight_horizontalness": 0.15,
        "weight_vertical_stroke": 0.2,
        "weight_boundary": 0.25,
        "residual_scale": 0.03,
        "residual_noise_floor": 0.001,
        "horizontal_scale_deg": 10.0,
        "slope_noise_floor_deg": 0.25,
    },
    # Cylindrical isometric unrolling (T5). Appended at the end to minimise
    # merge conflicts with parallel geometry tickets.
    "geometry": {
        "interpolation": "linear",
        "min_rectangularity": 0.9,
        "rectangularity_residual_scale": 0.05,
        "isometric_tolerance": 0.002,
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
        # Surface model selection + cone/general models (T6). Appended at the
        # end to minimise merge conflicts with parallel geometry tickets.
        "model_tolerance": 0.002,
        "model_tolerance_cylinder": 0.0008,
        "model_tolerance_cone": 0.0015,
        "model_tolerance_general_developable": 0.001,
        "model_infeasible_residual": 1.0,
        "cone_contour_points": 160,
        "cone_max_nfev": 60,
        "cone_flat_apex_y_factor": 1.18,
        "cone_initial_scale": 0.9,
        "general_boundary_samples": 600,
        "general_height_smooth_degree": 10,
        "general_depth_min": 1.0,
        "general_depth_max": 1.0e9,
    },
    # Rule-based deformation classifier (T7). Appended last to minimise merge
    # conflicts with parallel tickets.
    "classifier": {
        "curvature_zero_tol": 0.02,
        "boundary_sag_zero_tol": 0.005,
        "boundary_residual_flat_max": 0.003,
        "vertical_stroke_straight_min": 0.85,
        "boundary_rectangularity_flat_min": 0.85,
        "unclassified_confidence_max": 0.2,
    },
    # Crease detection / dual-evidence / block splitting (T8). Appended at the
    # end to minimise merge conflicts with parallel tickets.
    "crease": {
        "ridge_smooth_sigma": 1.0,
        "ridge_profile_half_width_px": 9,
        "ridge_edge_margin_frac": 0.06,
        "ridge_min_strength": 0.15,
        "ridge_min_contrast": 20.0,
        "ridge_band_count": 5,
        "ridge_min_band_support": 0.6,
        "ridge_band_peak_ratio": 0.5,
        "ridge_band_search_px": 8.0,
        "ridge_line_max_slope": 0.25,
        "curvature_point_margin_px": 1.5,
        "curvature_min_side_points": 6,
        "curvature_min_lines": 3,
        "curvature_point_outlier_px": 2.5,
        "curvature_sign_change_min_magnitude": 0.005,
        "block_min_area_fraction": 0.05,
        "splitting_min_width_fraction": 0.12,
        "block_curvature_min": 0.012,
        "crease_line_tolerance_px": 4.0,
        "truth_deviation_tolerance": 0.002,
    },
    # End-to-end acceptance/report targets (T10). Appended last to minimise
    # merge conflicts with parallel tickets.
    "acceptance": {
        "min_isometric_deviation_ratio": 0.95,
        "min_classification_accuracy": 0.95,
        "min_quality_improvement_ratio": 1.0,
        "sample_spot_check_pages": 20,
    },
}


class ConfigLoader:
    """Loads the built-in defaults merged with an optional TOML config file."""

    @classmethod
    def load(cls, path=None):
        """Return the built-in defaults merged with the TOML file at `path`, if any."""
        config = copy.deepcopy(DEFAULT_CONFIG)
        if path is not None:
            with Path(path).open("rb") as fh:
                user_config = tomllib.load(fh)
            cls._merge(config, user_config)
        return config

    @staticmethod
    def _merge(base, override):
        for key, value in override.items():
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                ConfigLoader._merge(base[key], value)
            else:
                base[key] = value
