"""Crease rectification tool adapter: monotonic block-split unroll."""

from __future__ import annotations

import math

import cv2
import numpy as np

from cassiopeia.cues import CueResult, get_backend
from cassiopeia.geom.crease import (
    build_crease_model,
    crease_cfg,
    crease_split_u,
    detect_crease_evidence,
)
from cassiopeia.geom.models import model_cfg
from cassiopeia.geom.unroll import extract_boundary_curves
from pyxis.adapters.crease import (
    build_crease_op,
    crease_params_valid,
    transform_curves_forward,
)
from pyxis.core.actions import ActionStatus, RestorationAction
from pyxis.core.plan import GeometryOp
from pyxis.core.tools import ToolOutcome, ToolReport


class CreaseRectificationTool:
    """Crease handling action with its own monotonicity contract.

    Applicable domain: pages with dual-evidence crease detection (in-page ridge
    plus opposite text-line curvature signs across the ridge), measurable page
    boundary curves (taken from the current rendered page, or mapped forward
    from the original page through prior geometry ops when the current page
    fills the frame), and a reliable crease cross-section model. Within that
    domain the tool only commits a new plan when the candidate strictly lowers
    remaining geometric degradation. Flat pages, curved pages without crease
    evidence, low-cue pages, unreliable models and unrepresentable updates
    report ``not_applicable`` and keep the state unchanged. Repeating the
    action after convergence reports ``converged`` with the same plan.
    """

    action = RestorationAction.CREASE

    def __init__(
        self,
        renderer,
        estimator,
        *,
        config=None,
        convergence_threshold: float = 0.004,
        min_improvement: float = 1e-4,
        max_fit_residual: float = 0.01,
        min_content_ratio: float = 0.5,
    ):
        self.renderer = renderer
        self.estimator = estimator
        self.config = config
        self.convergence_threshold = float(convergence_threshold)
        self.min_improvement = float(min_improvement)
        self.max_fit_residual = float(max_fit_residual)
        self.min_content_ratio = float(min_content_ratio)
        self._cue_backend = None

    def _cues(self, page: np.ndarray):
        if self._cue_backend is None:
            self._cue_backend = get_backend(cfg=self.config)
        bgr = np.ascontiguousarray(np.asarray(page)[:, :, :3][:, :, ::-1])
        try:
            return self._cue_backend.extract(bgr, self.config)
        except Exception:
            return CueResult(backend=getattr(self._cue_backend, "name", "unknown"))

    @staticmethod
    def _content_energy(page: np.ndarray) -> float:
        gray = cv2.cvtColor(
            np.ascontiguousarray(page[:, :, :3]), cv2.COLOR_RGB2GRAY
        ).astype(np.float64)
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        return float(np.hypot(gx, gy).mean())

    @staticmethod
    def _report(plan, status, reason, before, after):
        return ToolOutcome(
            plan,
            ToolReport(
                status=status,
                reason=reason,
                degradation_before=before,
                degradation_after=after,
            ),
        )

    def apply(self, state) -> ToolOutcome:
        current_page = self.renderer.render(state.original, state.plan)
        before = self.estimator.estimate(current_page)
        cues = self._cues(current_page)
        evidence = detect_crease_evidence(current_page, cues, self.config)
        detected = bool(evidence.get("crease_detected"))

        has_crease = any(
            isinstance(op, GeometryOp) and op.kind == "crease"
            for op in state.plan.geometry_ops()
        )
        if has_crease:
            if not detected or before.geometry <= self.convergence_threshold:
                return self._report(
                    state.plan,
                    ActionStatus.CONVERGED,
                    "already_rectified",
                    before,
                    before,
                )
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "crease_not_composable",
                before,
                before,
            )

        if not detected:
            ridge = bool(evidence.get("ridge_present"))
            curvature = bool(evidence.get("curvature_sign_change"))
            if ridge and not curvature:
                reason = "crease_evidence_insufficient:ridge_only"
            elif curvature and not ridge:
                reason = "crease_evidence_insufficient:curvature_only"
            else:
                reason = "no_crease_evidence"
            return self._report(
                state.plan, ActionStatus.NOT_APPLICABLE, reason, before, before
            )

        curves = extract_boundary_curves(current_page, self.config)
        if curves is None and state.plan.has_geometry():
            original_curves = extract_boundary_curves(state.original, self.config)
            if original_curves is not None:
                curves = transform_curves_forward(original_curves, state.plan)
        if curves is None:
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "no_page_boundary",
                before,
                before,
            )

        ridge = evidence.get("ridge_line")
        if not isinstance(ridge, dict):
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "no_crease_ridge",
                before,
                before,
            )
        crease_x = float(ridge.get("x_at_mid", ridge.get("point", [math.nan])[0]))
        if not math.isfinite(crease_x):
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "invalid_crease_line",
                before,
                before,
            )
        x0_page = float(curves.x_left)
        x1_page = float(curves.x_right)
        if crease_x <= x0_page or crease_x >= x1_page:
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "crease_outside_page",
                before,
                before,
            )
        ccfg = crease_cfg(self.config)
        left_frac = (crease_x - x0_page) / max(x1_page - x0_page, 1e-9)
        right_frac = (x1_page - crease_x) / max(x1_page - x0_page, 1e-9)
        min_area = float(ccfg["block_min_area_fraction"])
        if left_frac < min_area or right_frac < min_area:
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "crease_block_too_small",
                before,
                before,
            )

        height, width = current_page.shape[:2]
        model, residual = build_crease_model(
            curves,
            int(width),
            int(height),
            int(width),
            cues=cues,
            config=self.config,
            center_x=crease_x,
        )
        if model is None:
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "crease_model_unavailable",
                before,
                before,
            )
        if not math.isfinite(residual) or residual > self.max_fit_residual:
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                f"model_fit_unreliable:general_developable:{residual:.4f}",
                before,
                before,
            )
        u_split = crease_split_u(model, crease_x)
        if u_split is None:
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "crease_split_unavailable",
                before,
                before,
            )
        width_out = int(model.width_out)
        height_out = int(model.height_out)
        u_split_val = float(np.clip(u_split, 0.0, float(width_out)))
        w_left = int(round(u_split_val))
        min_width = float(ccfg["splitting_min_width_fraction"]) * width_out
        if w_left < min_width or (width_out - w_left) < min_width:
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "crease_split_too_narrow",
                before,
                before,
            )

        inset = float(model_cfg(self.config).get("edge_inset_px", 0.5))
        try:
            op = build_crease_op(
                model, crease_x, u_split_val, width_out, height_out, inset
            )
        except Exception:
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "unrepresentable_update",
                before,
                before,
            )
        if not crease_params_valid(op):
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "unrepresentable_update",
                before,
                before,
            )

        candidate_plan = state.plan.append(op)
        candidate_page = self.renderer.render(state.original, candidate_plan)
        after = self.estimator.estimate(candidate_page)

        before_energy = self._content_energy(current_page)
        after_energy = self._content_energy(candidate_page)
        if before_energy > 0.0 and after_energy < self.min_content_ratio * before_energy:
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "content_not_preserved",
                before,
                after,
            )

        if after.improved_over(before, self.min_improvement):
            return self._report(
                candidate_plan,
                ActionStatus.IMPROVED,
                "crease_rectified:blocks=2",
                before,
                after,
            )
        return self._report(
            state.plan,
            ActionStatus.NOT_APPLICABLE,
            "no_reliable_improvement",
            before,
            after,
        )
