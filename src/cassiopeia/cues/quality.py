"""Rectification quality scoring and classifier-feature views from cues (T4)."""

from __future__ import annotations

import math

_QUALITY_DEFAULTS = {
    "weight_text_straightness": 0.4,
    "weight_horizontalness": 0.15,
    "weight_vertical_stroke": 0.2,
    "weight_boundary": 0.25,
    "residual_scale": 0.03,
    "residual_noise_floor": 0.001,
    "horizontal_scale_deg": 10.0,
    "slope_noise_floor_deg": 0.25,
}


class QualitySettings:
    """Merged ``[quality]`` scoring weights with built-in defaults."""

    @classmethod
    def from_config(cls, cfg=None) -> dict:
        merged = dict(_QUALITY_DEFAULTS)
        if isinstance(cfg, dict):
            section = cfg.get("quality")
            if isinstance(section, dict):
                merged.update(section)
        return merged


class RectificationQuality:
    """Combines cue straightness metrics into a [0, 1] score (higher = better)."""

    @classmethod
    def score(cls, result, cfg=None) -> float:
        """Combine cue straightness metrics into a [0, 1] score."""
        qcfg = QualitySettings.from_config(cfg)
        components: list[tuple[float, float]] = []

        if result.text_line_count > 0 and result.text_line_residual is not None:
            # Small noise floors keep sub-noise residuals/slopes from dominating
            # score changes between nearly identical flat rectifications.
            residual = max(
                0.0,
                float(result.text_line_residual) - float(qcfg["residual_noise_floor"]),
            )
            scale = max(float(qcfg["residual_scale"]), 1e-6)
            q_straight = math.exp(-residual / scale)
            components.append((float(qcfg["weight_text_straightness"]), q_straight))
            if result.horizontal_slope_mean_deg is not None:
                h_scale = max(float(qcfg["horizontal_scale_deg"]), 1e-6)
                slope = max(
                    0.0,
                    abs(float(result.horizontal_slope_mean_deg))
                    - float(qcfg["slope_noise_floor_deg"]),
                )
                q_horiz = math.exp(-slope / h_scale)
                components.append((float(qcfg["weight_horizontalness"]), q_horiz))

        if result.vertical_stroke_count > 0:
            components.append(
                (
                    float(qcfg["weight_vertical_stroke"]),
                    cls._clip01(result.vertical_stroke_straightness),
                )
            )

        if result.boundary_found and result.boundary_rectangularity is not None:
            components.append(
                (
                    float(qcfg["weight_boundary"]),
                    cls._clip01(result.boundary_rectangularity),
                )
            )

        total_weight = sum(weight for weight, _ in components if weight > 0)
        if total_weight <= 0:
            return 0.0
        score = sum(weight * value for weight, value in components if weight > 0)
        return cls._clip01(score / total_weight)

    @staticmethod
    def _clip01(value):
        return float(min(1.0, max(0.0, value)))


class CueFeatureView:
    """Classifier feature view (T7) derived from a page's cue result."""

    @classmethod
    def from_cues(cls, result, cfg=None) -> dict:
        return {
            "boundary_quad_residual": result.boundary_quad_residual,
            "boundary_rectangularity": result.boundary_rectangularity,
            "text_line_count": int(result.text_line_count),
            "coverage": float(result.coverage),
            "text_line_curvature_mean": float(result.curvature_mean),
            "text_line_curvature_abs_mean": float(result.curvature_abs_mean),
            "text_line_curvature_sign_consistency": float(
                result.curvature_sign_consistency
            ),
            "text_line_residual": result.text_line_residual,
            "horizontal_slope_mean_deg": result.horizontal_slope_mean_deg,
            "vertical_stroke_straightness": float(result.vertical_stroke_straightness),
            "vertical_stroke_count": int(result.vertical_stroke_count),
            "ridge_present": bool(result.ridges),
            "cue_sufficiency": bool(result.cue_sufficiency),
        }
