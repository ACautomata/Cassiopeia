"""Rule-based deformation classifier (T7, ADR 0002).

Pure logic: a feature dictionary goes in, a deformation class, a confidence in
``[0, 1]`` derived from the rule margins, and the per-rule scores come out.
No machine learning is involved; every threshold lives in ``[classifier]`` and
every input feature value is recorded in the per-page log.

Classes (four branches):
  ``flat``             planar page -> homography rectification (T3)
  ``smoothly_curved``  developable curved page -> unroll (T5/T6)
  ``creased``          crease evidence (provisional before T8) -> curved branch
                       with the ``crease_unhandled`` flag
  ``unclassified``     insufficient cues -> boundary homography fallback or
                       pass-through, both flagged ``low_confidence``
"""

from __future__ import annotations

import numpy as np

from cassiopeia.cues.quality import features_from_cues

CLASSES = ("flat", "smoothly_curved", "creased", "unclassified")

_CLASSIFIER_DEFAULTS = {
    "curvature_zero_tol": 0.02,
    "boundary_sag_zero_tol": 0.005,
    "boundary_residual_flat_max": 0.003,
    "vertical_stroke_straight_min": 0.85,
    "boundary_rectangularity_flat_min": 0.9,
    "crease_sign_consistency_min": 0.6,
    "crease_curvature_abs_min": 0.02,
    "crease_curvature_abs_max": 0.2,
    "crease_both_signs_mean_ratio": 0.25,
    "crease_boundary_kink_min": 0.045,
    "crease_boundary_kink_ratio": 0.85,
    "unclassified_confidence_max": 0.2,
}


class Classification:
    """Result of :func:`classify` (plain JSON-friendly value object)."""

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


def classifier_cfg(cfg=None) -> dict:
    merged = dict(_CLASSIFIER_DEFAULTS)
    if isinstance(cfg, dict):
        section = cfg.get("classifier")
        if isinstance(section, dict):
            merged.update(section)
    return merged


def _float(value, default=0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(default)
    if value != value or value in (float("inf"), float("-inf")):
        return float(default)
    return value


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return float(min(high, max(low, value)))


def _boundary_kink_residual(curves) -> float | None:
    """Provisional crease-like kink signal on the page top/bottom boundary curves.

    The deviation of each boundary curve from its chord (normalised by the
    median page height) is fitted by a cubic; a sharp crease leaves a much
    larger normalised residual than a smooth curved page (a cylinder's boundary
    is well approximated by a low-order smooth curve).  T8 replaces this with
    ridge detection + text-line curvature sign change.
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


def build_features(cues, boundary_curves=None, cfg=None) -> dict:
    """Classifier feature dictionary from a ``CueResult`` and boundary curves.

    Starts from the T4 feature view (so all T4 feature names are present) and
    adds the boundary-presence, boundary height-sag and boundary kink signals.
    """
    features = dict(features_from_cues(cues, cfg))
    features["boundary_found"] = bool(cues.boundary_found)
    features["ridge_present"] = bool(cues.ridges)
    if boundary_curves is not None:
        features["boundary_height_sag"] = float(boundary_curves.height_sag)
        features["boundary_kink_residual"] = _boundary_kink_residual(boundary_curves)
    else:
        features["boundary_height_sag"] = None
        features["boundary_kink_residual"] = None
    return features


def _flat_margins(features: dict, cfg: dict) -> dict:
    """Normalised margins for each flat-page criterion (>= 0 means satisfied)."""
    margins = {}
    curv = max(
        abs(_float(features.get("text_line_curvature_mean"))),
        abs(_float(features.get("text_line_curvature_abs_mean"))),
    )
    tol = max(_float(cfg["curvature_zero_tol"]), 1e-9)
    margins["curvature"] = (tol - curv) / tol

    sag = features.get("boundary_height_sag")
    sag_tol = max(_float(cfg["boundary_sag_zero_tol"]), 1e-9)
    if sag is None:
        margins["boundary_sag"] = 1.0
    else:
        margins["boundary_sag"] = (sag_tol - abs(_float(sag))) / sag_tol

    residual = features.get("boundary_quad_residual")
    res_max = max(_float(cfg["boundary_residual_flat_max"]), 1e-9)
    if residual is None:
        margins["boundary_residual"] = -1.0
    else:
        margins["boundary_residual"] = (res_max - _float(residual)) / res_max

    stroke_min = _float(cfg["vertical_stroke_straight_min"])
    if int(_float(features.get("vertical_stroke_count"))) <= 0:
        margins["vertical_stroke"] = 1.0
    else:
        stroke = _float(features.get("vertical_stroke_straightness"))
        margins["vertical_stroke"] = (stroke - stroke_min) / max(1.0 - stroke_min, 1e-9)

    rect_min = _float(cfg["boundary_rectangularity_flat_min"])
    rect = features.get("boundary_rectangularity")
    if rect is None:
        margins["boundary_rectangularity"] = -1.0
    else:
        margins["boundary_rectangularity"] = (
            _float(rect) - rect_min
        ) / max(1.0 - rect_min, 1e-9)
    return margins


def _curved_violations(features: dict, cfg: dict) -> dict:
    """How strongly each feature violates the flat-page criteria (larger = more curved)."""
    curv = max(
        abs(_float(features.get("text_line_curvature_mean"))),
        abs(_float(features.get("text_line_curvature_abs_mean"))),
    )
    tol = max(_float(cfg["curvature_zero_tol"]), 1e-9)
    violations = {"curvature": (curv - tol) / tol}

    sag = features.get("boundary_height_sag")
    sag_tol = max(_float(cfg["boundary_sag_zero_tol"]), 1e-9)
    violations["boundary_sag"] = (
        0.0 if sag is None else (abs(_float(sag)) - sag_tol) / sag_tol
    )

    residual = features.get("boundary_quad_residual")
    res_max = max(_float(cfg["boundary_residual_flat_max"]), 1e-9)
    violations["boundary_residual"] = (
        0.0 if residual is None else (_float(residual) - res_max) / res_max
    )

    stroke_min = _float(cfg["vertical_stroke_straight_min"])
    if int(_float(features.get("vertical_stroke_count"))) > 0:
        stroke = _float(features.get("vertical_stroke_straightness"))
        violations["vertical_stroke"] = (stroke_min - stroke) / max(1.0 - stroke_min, 1e-9)
    else:
        violations["vertical_stroke"] = 0.0

    rect_min = _float(cfg["boundary_rectangularity_flat_min"])
    rect = features.get("boundary_rectangularity")
    violations["boundary_rectangularity"] = (
        0.0 if rect is None else (rect_min - _float(rect)) / max(1.0 - rect_min, 1e-9)
    )
    return violations


def _crease_evidence(features: dict, cfg: dict) -> tuple[bool, float]:
    """Provisional crease-like evidence (T8 replaces this with ridge + sign change).

    Evidence sources available before T8:
      * ``ridge_present`` (placeholder; cue backend currently always False),
      * low curvature sign consistency at moderate curvature (both curvature
        signs present strongly),
      * both-sign curvature (near-zero signed mean with large absolute mean)
        at moderate curvature,
      * a sharp kink on the page top/bottom boundary curve that is large
        relative to the text-line curvature (boundary-side crease signal).
    The moderate-curvature window keeps the extreme fan curvature of cone-like
    pages on the smoothly-curved branch.
    """
    ridge = bool(features.get("ridge_present"))
    curv_abs = abs(_float(features.get("text_line_curvature_abs_mean")))
    curv_mean = abs(_float(features.get("text_line_curvature_mean")))
    sign_cons = _float(features.get("text_line_curvature_sign_consistency"), 1.0)
    sign_min = max(_float(cfg["crease_sign_consistency_min"]), 1e-9)
    curv_min = _float(cfg["crease_curvature_abs_min"])
    curv_max = _float(cfg["crease_curvature_abs_max"])
    both_ratio = _float(cfg["crease_both_signs_mean_ratio"])

    evidence = 0.0
    if ridge:
        evidence = 1.0
    in_window = curv_min <= curv_abs <= curv_max
    if in_window:
        low_sign = (sign_min - sign_cons) / sign_min
        if low_sign > evidence:
            evidence = low_sign
        both_signs = curv_mean <= both_ratio * curv_abs
        if both_signs and curv_abs > 0.0:
            both_score = 1.0 - curv_mean / max(both_ratio * curv_abs, 1e-9)
            if both_score > evidence and sign_cons < 1.0:
                evidence = max(evidence, min(1.0, both_score * 0.5))

    # Boundary-side kink evidence: the top/bottom boundary curve has a sharp
    # kink (large cubic-fit residual) that is large relative to the text-line
    # curvature.  Smoothly curved pages (cylinder/general/cone) do not.
    kink = features.get("boundary_kink_residual")
    sag = features.get("boundary_height_sag")
    kink_min = _float(cfg["crease_boundary_kink_min"])
    kink_ratio = _float(cfg["crease_boundary_kink_ratio"])
    if (
        kink is not None
        and sag is not None
        and _float(sag) >= _float(cfg["boundary_sag_zero_tol"])
        and _float(kink) >= kink_min
        and _float(kink) >= kink_ratio * curv_abs
    ):
        kink_score = (_float(kink) - kink_min) / max(kink_min, 1e-9)
        if sag is not None and _float(sag) > 0.0 and kink / max(curv_abs, 1e-9) > 0:
            ratio_score = (_float(kink) / max(curv_abs, 1e-9) - kink_ratio) / max(
                kink_ratio, 1e-9
            )
            kink_score = max(kink_score, min(1.0, ratio_score))
        evidence = max(evidence, min(1.0, kink_score))

    evidence = _clip(evidence)
    return bool(evidence > 0.0), evidence


def classify(features: dict, cfg=None) -> Classification:
    """Classify one page from its extracted feature dictionary."""
    conf = classifier_cfg(cfg)
    feats = dict(features)
    raw_cues = (cfg or {}).get("cues", {}) if isinstance(cfg, dict) else {}
    min_lines = max(_float(raw_cues.get("min_text_lines", 3)), 1e-9)
    min_cov = max(_float(raw_cues.get("min_text_coverage", 0.02)), 1e-9)

    flat_margins = _flat_margins(feats, conf)
    flat_margin = min(flat_margins.values())
    violations = _curved_violations(feats, conf)
    curved_score = max(violations.values())
    crease_candidate, crease_score = _crease_evidence(feats, conf)

    if not bool(feats.get("cue_sufficiency", False)):
        ratio = min(
            _float(feats.get("text_line_count")) / min_lines,
            _float(feats.get("coverage")) / min_cov,
        )
        confidence = float(
            min(_float(conf["unclassified_confidence_max"]), 0.5 * _clip(ratio))
        )
        scores = {
            "flat_margin": float(flat_margin),
            "flat_margins": {k: float(v) for k, v in flat_margins.items()},
            "curved_score": float(curved_score),
            "curved_violations": {k: float(v) for k, v in violations.items()},
            "crease_score": float(crease_score),
            "reasons": ["insufficient_cues"],
        }
        return Classification(
            "unclassified", confidence, feats, crease_candidate, scores
        )

    if crease_candidate:
        confidence = _clip(0.5 + 0.49 * _clip(crease_score))
        scores = {
            "flat_margin": float(flat_margin),
            "flat_margins": {k: float(v) for k, v in flat_margins.items()},
            "curved_score": float(curved_score),
            "curved_violations": {k: float(v) for k, v in violations.items()},
            "crease_score": float(crease_score),
            "reasons": ["crease_evidence"],
        }
        return Classification(
            "creased", confidence, feats, True, scores
        )

    if flat_margin >= 0.0:
        confidence = _clip(0.5 + 0.49 * _clip(flat_margin))
        reasons = ["flat_criteria_satisfied"]
        if flat_margin < 0.2:
            reasons.append("near_threshold")
        scores = {
            "flat_margin": float(flat_margin),
            "flat_margins": {k: float(v) for k, v in flat_margins.items()},
            "curved_score": float(curved_score),
            "curved_violations": {k: float(v) for k, v in violations.items()},
            "crease_score": float(crease_score),
            "reasons": reasons,
        }
        return Classification("flat", confidence, feats, False, scores)

    confidence = _clip(0.5 + 0.49 * _clip(curved_score))
    reasons = ["curvature_or_boundary_deviation"]
    if curved_score < 0.2:
        reasons.append("near_threshold")
    scores = {
        "flat_margin": float(flat_margin),
        "flat_margins": {k: float(v) for k, v in flat_margins.items()},
        "curved_score": float(curved_score),
        "curved_violations": {k: float(v) for k, v in violations.items()},
        "crease_score": float(crease_score),
        "reasons": reasons,
    }
    return Classification("smoothly_curved", confidence, feats, False, scores)
