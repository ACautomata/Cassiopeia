"""Crease rectification tool adapter: monotonic block-split unroll."""

from __future__ import annotations

import math

import numpy as np

from cassiopeia.geom.crease import (
    CreaseBlockRectifier,
    CreaseEvidenceDetector,
    CreaseModelBuilder,
    CreaseSettings,
)
from cassiopeia.geom.models import SurfaceModelSettings
from cassiopeia.geom.unroll import BoundaryCurveExtractor
from pyxis.adapters.crease import (
    CreaseOpBuilder,
    CreaseSampling,
    CurveFrameTransform,
)
from pyxis.adapters.cues import CueExtractor
from pyxis.adapters.tools.contract import ToolContract
from pyxis.core.actions import ActionStatus, RestorationAction
from pyxis.core.plan import GeometryOp
from pyxis.core.tools import ToolOutcome


class CreaseRectifier:
    """Crease handling action with its own monotonicity contract.

    Applicable domain: pages with dual-evidence crease detection (in-page ridge
    plus opposite text-line curvature signs across the ridge), measurable page
    boundary curves (taken from the current rendered page, or mapped forward
    from the original page through prior geometry ops when the current page
    fills the frame), and a reliable crease cross-section model. Within that
    domain the tool only commits a new plan when the candidate strictly lowers
    the unified restoration target (geometry, photometric and content). Flat
    pages, curved pages without crease evidence, low-cue pages, unreliable
    models and unrepresentable updates report ``not_applicable`` and keep the
    state unchanged. Repeating the action after convergence reports
    ``converged`` with the same plan.
    """

    action = RestorationAction.CREASE

    def __init__(
        self,
        renderer,
        target,
        *,
        config=None,
        convergence_threshold: float = 0.004,
        min_improvement: float = 1e-4,
        max_fit_residual: float = 0.01,
        content_limit: float = 0.05,
    ):
        self.renderer = renderer
        self.contract = ToolContract(
            target, min_improvement=min_improvement, content_limit=content_limit
        )
        self.config = config
        self.convergence_threshold = float(convergence_threshold)
        self.max_fit_residual = float(max_fit_residual)
        self._cue_extractor = CueExtractor(config)
        self._op_builder = CreaseOpBuilder()
        self._curve_transform = CurveFrameTransform()

    def apply(self, state) -> ToolOutcome:
        current_page = self.renderer.render(state.original, state.plan)
        before = self.contract.measure(current_page, state.original)
        cues = self._cue_extractor.extract(current_page)
        evidence = CreaseEvidenceDetector(self.config).detect(current_page, cues)
        detected = bool(evidence.get("crease_detected"))

        has_crease = any(
            isinstance(op, GeometryOp) and op.kind == "crease"
            for op in state.plan.geometry_ops()
        )
        if has_crease:
            if not detected or before.geometry <= self.convergence_threshold:
                return ToolOutcome.of(
                    state.plan,
                    ActionStatus.CONVERGED,
                    "already_rectified",
                    before,
                    before,
                    current_page=current_page,
                    candidate_page=current_page,
                )
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "crease_not_composable",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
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
            return ToolOutcome.of(
                state.plan, ActionStatus.NOT_APPLICABLE, reason, before, before
            )

        curve_extractor = BoundaryCurveExtractor(self.config)
        curves = curve_extractor.extract(current_page)
        if curves is None and state.plan.has_geometry():
            original_curves = curve_extractor.extract(state.original)
            if original_curves is not None:
                curves = self._curve_transform.map_forward(original_curves, state.plan)
        if curves is None:
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "no_page_boundary",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )

        ridge = evidence.get("ridge_line")
        if not isinstance(ridge, dict):
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "no_crease_ridge",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )
        crease_x = float(ridge.get("x_at_mid", ridge.get("point", [math.nan])[0]))
        if not math.isfinite(crease_x):
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "invalid_crease_line",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )
        x0_page = float(curves.x_left)
        x1_page = float(curves.x_right)
        if crease_x <= x0_page or crease_x >= x1_page:
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "crease_outside_page",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )
        ccfg = CreaseSettings.from_config(self.config)
        left_frac = (crease_x - x0_page) / max(x1_page - x0_page, 1e-9)
        right_frac = (x1_page - crease_x) / max(x1_page - x0_page, 1e-9)
        min_area = float(ccfg["block_min_area_fraction"])
        if left_frac < min_area or right_frac < min_area:
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "crease_block_too_small",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )

        height, width = current_page.shape[:2]
        model, residual = CreaseModelBuilder(self.config).build(
            curves,
            int(width),
            int(height),
            int(width),
            cues=cues,
            center_x=crease_x,
        )
        if model is None:
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "crease_model_unavailable",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )
        if not math.isfinite(residual) or residual > self.max_fit_residual:
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                f"model_fit_unreliable:general_developable:{residual:.4f}",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )
        u_split = CreaseBlockRectifier(self.config).split_u(model, crease_x)
        if u_split is None:
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "crease_split_unavailable",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )
        width_out = int(model.width_out)
        height_out = int(model.height_out)
        u_split_val = float(np.clip(u_split, 0.0, float(width_out)))
        w_left = int(round(u_split_val))
        min_width = float(ccfg["splitting_min_width_fraction"]) * width_out
        if w_left < min_width or (width_out - w_left) < min_width:
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "crease_split_too_narrow",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )

        inset = float(
            SurfaceModelSettings.from_config(self.config).get("edge_inset_px", 0.5)
        )
        try:
            op = self._op_builder.build(
                model, crease_x, u_split_val, width_out, height_out, inset
            )
        except Exception:
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "unrepresentable_update",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )
        if not CreaseSampling.params_valid(op):
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "unrepresentable_update",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )

        candidate_plan = state.plan.append(op)
        candidate_page = self.renderer.render(state.original, candidate_plan)
        after = self.contract.measure(candidate_page, state.original)

        accepted, decision_reason = self.contract.decide(before, after)
        if accepted:
            return ToolOutcome.of(
                candidate_plan,
                ActionStatus.IMPROVED,
                "crease_rectified:blocks=2",
                before,
                after,
                current_page=current_page,
                candidate_page=candidate_page,
            )
        return ToolOutcome.of(
            state.plan,
            ActionStatus.NOT_APPLICABLE,
            decision_reason,
            before,
            before,
            current_page=current_page,
            candidate_page=current_page,
        )
