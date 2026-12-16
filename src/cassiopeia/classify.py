"""Rule-based deformation classifier (T7, ADR 0002).

Pure logic: a feature dictionary goes in, a deformation class, a confidence in
``[0, 1]`` derived from the rule margins, and the per-rule scores come out.
No machine learning is involved; every threshold lives in ``[classifier]`` and
every input feature value is recorded in the per-page log.

Classes (four branches):
  ``flat``             planar page -> homography rectification (T3)
  ``smoothly_curved``  developable curved page -> unroll (T5/T6)
  ``creased``          dual-evidence crease (ridge line + text-line curvature
                       sign change) -> split along the crease, per-block
                       classification and rectification, then stitch (T8)
  ``unclassified``     insufficient cues -> boundary homography fallback or
                       pass-through, both flagged ``low_confidence``
"""

from __future__ import annotations

import numpy as np

from cassiopeia.cues.quality import CueFeatureView

CLASSES = ("flat", "smoothly_curved", "creased", "unclassified")

_CLASSIFIER_DEFAULTS = {
    "curvature_zero_tol": 0.02,
    "boundary_sag_zero_tol": 0.005,
    "boundary_residual_flat_max": 0.003,
    "vertical_stroke_straight_min": 0.85,
    "boundary_rectangularity_flat_min": 0.85,
    "unclassified_confidence_max": 0.2,
}


class Classification:
    """Result of :meth:`DeformationClassifier.classify` (plain JSON-friendly value object)."""

    __slots__ = ("deformation_class", "confidence", "features", "crease_candidate", "scores")

    def __init__(
        self,
        deformation_class: str,
        confidence: float,
        features: dict,
        crease_candidate: bool = False,
        scores: dict | None = None,
    ):
        self.deformation_class = deformation_class
        self.confidence = float(confidence)
        self.features = features
        self.crease_candidate = bool(crease_candidate)
        self.scores = scores or {}

    def as_log(self) -> dict:
        """Classifier stage payload for ``stages.classify``."""
        out = {
            "deformation_class": self.deformation_class,
            "confidence": self.confidence,
            "crease_candidate": self.crease_candidate,
        }
        out.update(self.scores)
        return out


class ClassifierSettings:
    """Merged ``[classifier]`` thresholds with built-in defaults."""

    @classmethod
    def from_config(cls, cfg=None) -> dict:
        merged = dict(_CLASSIFIER_DEFAULTS)
        if isinstance(cfg, dict):
            section = cfg.get("classifier")
            if isinstance(section, dict):
                merged.update(section)
        return merged


class ClassifierFeatureBuilder:
    """Builds the classifier feature dictionary from cues and boundary curves."""

    @classmethod
    def build(
        cls, cues, boundary_curves=None, cfg=None, crease_evidence=None
    ) -> dict:
        """Classifier feature dictionary from a ``CueResult`` and boundary curves.

        Starts from the T4 feature view (so all T4 feature names are present) and
        adds the boundary-presence, boundary height-sag and boundary kink signals
        plus the T8 crease evidence features (``ridge_present``,
        ``ridge_strength``, ``ridge_contrast``, ``ridge_support``, ``ridge_x``,
        ``curvature_sign_change``, ``curvature_left``, ``curvature_right`` and
        their signs).  ``crease_evidence`` is the dict returned by
        :meth:`cassiopeia.geom.crease.CreaseEvidenceDetector.detect`; without it the
        crease features default to "no evidence".
        """
        features = dict(CueFeatureView.from_cues(cues, cfg))
        features["boundary_found"] = bool(cues.boundary_found)
        features["ridge_present"] = bool(cues.ridges)
        features["ridge_strength"] = 0.0
        features["ridge_contrast"] = 0.0
        features["ridge_support"] = 0.0
        features["ridge_x"] = None
        features["curvature_sign_change"] = False
        features["curvature_left"] = 0.0
        features["curvature_right"] = 0.0
        features["sign_left"] = 0
        features["sign_right"] = 0
        if isinstance(crease_evidence, dict):
            features["ridge_present"] = bool(
                crease_evidence.get("ridge_present", features["ridge_present"])
            )
            features["ridge_strength"] = float(
                crease_evidence.get("ridge_strength", 0.0)
            )
            features["ridge_contrast"] = float(
                crease_evidence.get("ridge_contrast", 0.0)
            )
            features["ridge_support"] = float(
                crease_evidence.get("ridge_support", 0.0)
            )
            ridge_line = crease_evidence.get("ridge_line")
            if isinstance(ridge_line, dict) and "x_at_mid" in ridge_line:
                features["ridge_x"] = float(ridge_line["x_at_mid"])
            features["curvature_sign_change"] = bool(
                crease_evidence.get("curvature_sign_change", False)
            )
            features["curvature_left"] = float(
                crease_evidence.get("curvature_left", 0.0)
            )
            features["curvature_right"] = float(
                crease_evidence.get("curvature_right", 0.0)
            )
            features["sign_left"] = int(crease_evidence.get("sign_left", 0))
            features["sign_right"] = int(crease_evidence.get("sign_right", 0))
        if boundary_curves is not None:
            features["boundary_height_sag"] = float(boundary_curves.height_sag)
            features["boundary_kink_residual"] = cls._boundary_kink_residual(
                boundary_curves
            )
        else:
            features["boundary_height_sag"] = None
            features["boundary_kink_residual"] = None
        return features

    @classmethod
    def _boundary_kink_residual(cls, curves) -> float | None:
        """Boundary-curve kink diagnostic (feature only, not crease evidence).

        The deviation of each boundary curve from its chord (normalised by the
        median page height) is fitted by a cubic; a sharp corner leaves a larger
        normalised residual than a smooth curved page.  Crease classification
        itself uses the T8 dual evidence (ridge line + curvature sign change).
        """
        try:
            xs = curves.xs
            y_top = curves.y_top
            y_bottom = curves.y_bottom
        except AttributeError:
            return None
        span = float(xs[-1] - xs[0])
        height = float(np.median(y_bottom - y_top))
        if span <= 1e-9 or height <= 1e-9 or len(xs) < 8:
            return None
        t = ((np.asarray(xs, dtype=float) - xs[0]) / span - 0.5) * 2.0
        residuals = []
        for y in (y_top, y_bottom):
            y = np.asarray(y, dtype=float)
            chord = y[0] + (y[-1] - y[0]) * (np.asarray(xs, dtype=float) - xs[0]) / span
            dev = (y - chord) / height
            peak = float(np.abs(dev).max())
            if peak <= 1e-9:
                residuals.append(0.0)
                continue
            coef = np.polyfit(t, dev, 3)
            rms = float(np.sqrt(np.mean((dev - np.polyval(coef, t)) ** 2)))
            residuals.append(rms / peak)
        return float(max(residuals)) if residuals else None


class DeformationRules:
    """Flat-page margins, curved-page violations and dual-evidence crease rule."""

    @classmethod
    def as_float(cls, value, default=0.0) -> float:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return float(default)
        if value != value or value in (float("inf"), float("-inf")):
            return float(default)
        return value

    @classmethod
    def clip(cls, value: float, low: float = 0.0, high: float = 1.0) -> float:
        return float(min(high, max(low, value)))

    @classmethod
    def flat_margins(cls, features: dict, cfg: dict) -> dict:
        """Normalised margins for each flat-page criterion (>= 0 means satisfied)."""
        margins = {}
        curv = max(
            abs(cls.as_float(features.get("text_line_curvature_mean"))),
            abs(cls.as_float(features.get("text_line_curvature_abs_mean"))),
        )
        tol = max(cls.as_float(cfg["curvature_zero_tol"]), 1e-9)
        margins["curvature"] = (tol - curv) / tol

        sag = features.get("boundary_height_sag")
        sag_tol = max(cls.as_float(cfg["boundary_sag_zero_tol"]), 1e-9)
        if sag is None:
            margins["boundary_sag"] = 1.0
        else:
            margins["boundary_sag"] = (sag_tol - abs(cls.as_float(sag))) / sag_tol

        residual = features.get("boundary_quad_residual")
        res_max = max(cls.as_float(cfg["boundary_residual_flat_max"]), 1e-9)
        if residual is None:
            margins["boundary_residual"] = -1.0
        else:
            margins["boundary_residual"] = (res_max - cls.as_float(residual)) / res_max

        stroke_min = cls.as_float(cfg["vertical_stroke_straight_min"])
        if int(cls.as_float(features.get("vertical_stroke_count"))) <= 0:
            margins["vertical_stroke"] = 1.0
        else:
            stroke = cls.as_float(features.get("vertical_stroke_straightness"))
            margins["vertical_stroke"] = (stroke - stroke_min) / max(1.0 - stroke_min, 1e-9)

        rect_min = cls.as_float(cfg["boundary_rectangularity_flat_min"])
        rect = features.get("boundary_rectangularity")
        if rect is None:
            margins["boundary_rectangularity"] = -1.0
        else:
            margins["boundary_rectangularity"] = (
                cls.as_float(rect) - rect_min
            ) / max(1.0 - rect_min, 1e-9)
        return margins

    @classmethod
    def curved_violations(cls, features: dict, cfg: dict) -> dict:
        """How strongly each feature violates the flat-page criteria (larger = more curved)."""
        curv = max(
            abs(cls.as_float(features.get("text_line_curvature_mean"))),
            abs(cls.as_float(features.get("text_line_curvature_abs_mean"))),
        )
        tol = max(cls.as_float(cfg["curvature_zero_tol"]), 1e-9)
        violations = {"curvature": (curv - tol) / tol}

        sag = features.get("boundary_height_sag")
        sag_tol = max(cls.as_float(cfg["boundary_sag_zero_tol"]), 1e-9)
        violations["boundary_sag"] = (
            0.0 if sag is None else (abs(cls.as_float(sag)) - sag_tol) / sag_tol
        )

        residual = features.get("boundary_quad_residual")
        res_max = max(cls.as_float(cfg["boundary_residual_flat_max"]), 1e-9)
        violations["boundary_residual"] = (
            0.0 if residual is None else (cls.as_float(residual) - res_max) / res_max
        )

        stroke_min = cls.as_float(cfg["vertical_stroke_straight_min"])
        if int(cls.as_float(features.get("vertical_stroke_count"))) > 0:
            stroke = cls.as_float(features.get("vertical_stroke_straightness"))
            violations["vertical_stroke"] = (stroke_min - stroke) / max(1.0 - stroke_min, 1e-9)
        else:
            violations["vertical_stroke"] = 0.0

        rect_min = cls.as_float(cfg["boundary_rectangularity_flat_min"])
        rect = features.get("boundary_rectangularity")
        violations["boundary_rectangularity"] = (
            0.0 if rect is None else (rect_min - cls.as_float(rect)) / max(1.0 - rect_min, 1e-9)
        )
        return violations

    @classmethod
    def crease_evidence(cls, features: dict) -> tuple[bool, float]:
        """Dual-evidence crease rule (T8).

        A page is creased only when *both* independent evidences are present:
          * an in-page ridge line (``ridge_present``: near-vertical dark/bright
            ridge confirmed against its profile shoulders and across vertical
            bands), and
          * a text-line curvature sign change across that ridge
            (``curvature_sign_change``: left and right baseline curvatures have
            opposite signs with significant magnitude on both sides).

        A ridge alone (e.g. a gutter shadow on a smoothly curved page) or opposite
        curvature signs without a ridge are not creased.
        """
        ridge = bool(features.get("ridge_present"))
        sign_change = bool(features.get("curvature_sign_change"))
        evidence = 1.0 if (ridge and sign_change) else 0.0
        return bool(evidence > 0.0), evidence


class DeformationClassifier:
    """Classifies one page from its extracted feature dictionary."""

    @classmethod
    def classify(cls, features: dict, cfg=None) -> Classification:
        """Classify one page from its extracted feature dictionary."""
        conf = ClassifierSettings.from_config(cfg)
        feats = dict(features)
        raw_cues = (cfg or {}).get("cues", {}) if isinstance(cfg, dict) else {}
        min_lines = max(DeformationRules.as_float(raw_cues.get("min_text_lines", 3)), 1e-9)
        min_cov = max(DeformationRules.as_float(raw_cues.get("min_text_coverage", 0.02)), 1e-9)

        flat_margins = DeformationRules.flat_margins(feats, conf)
        flat_margin = min(flat_margins.values())
        violations = DeformationRules.curved_violations(feats, conf)
        curved_score = max(violations.values())
        crease_candidate, crease_score = DeformationRules.crease_evidence(feats)

        if not bool(feats.get("cue_sufficiency", False)):
            ratio = min(
                DeformationRules.as_float(feats.get("text_line_count")) / min_lines,
                DeformationRules.as_float(feats.get("coverage")) / min_cov,
            )
            confidence = float(
                min(
                    DeformationRules.as_float(conf["unclassified_confidence_max"]),
                    0.5 * DeformationRules.clip(ratio),
                )
            )
            scores = cls._scores(
                flat_margin, flat_margins, curved_score, violations, crease_score, ["insufficient_cues"]
            )
            return Classification(
                "unclassified", confidence, feats, crease_candidate, scores
            )

        if crease_candidate:
            confidence = DeformationRules.clip(
                0.5 + 0.49 * DeformationRules.clip(crease_score)
            )
            scores = cls._scores(
                flat_margin, flat_margins, curved_score, violations, crease_score, ["crease_evidence"]
            )
            return Classification(
                "creased", confidence, feats, True, scores
            )

        if flat_margin >= 0.0:
            confidence = DeformationRules.clip(
                0.5 + 0.49 * DeformationRules.clip(flat_margin)
            )
            reasons = ["flat_criteria_satisfied"]
            if flat_margin < 0.2:
                reasons.append("near_threshold")
            scores = cls._scores(
                flat_margin, flat_margins, curved_score, violations, crease_score, reasons
            )
            return Classification("flat", confidence, feats, False, scores)

        confidence = DeformationRules.clip(
            0.5 + 0.49 * DeformationRules.clip(curved_score)
        )
        reasons = ["curvature_or_boundary_deviation"]
        if curved_score < 0.2:
            reasons.append("near_threshold")
        scores = cls._scores(
            flat_margin, flat_margins, curved_score, violations, crease_score, reasons
        )
        return Classification("smoothly_curved", confidence, feats, False, scores)

    @classmethod
    def _scores(
        cls, flat_margin, flat_margins, curved_score, violations, crease_score, reasons
    ):
        return {
            "flat_margin": float(flat_margin),
            "flat_margins": {k: float(v) for k, v in flat_margins.items()},
            "curved_score": float(curved_score),
            "curved_violations": {k: float(v) for k, v in violations.items()},
            "crease_score": float(crease_score),
            "reasons": reasons,
        }
