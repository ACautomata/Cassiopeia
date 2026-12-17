"""Curved-surface unrolling tool adapter: monotonic isometric unroll."""

from __future__ import annotations

import math

from cassiopeia.geom.crease import CreaseEvidenceDetector
from cassiopeia.geom.models import (
    SurfaceModelEvaluator,
    SurfaceModelSelector,
    SurfaceModelSettings,
)
from cassiopeia.geom.unroll import BoundaryCurveExtractor
from pyxis.adapters.cues import CueExtractor
from pyxis.adapters.tools.contract import ToolContract
from pyxis.adapters.unroll import UnrollOpBuilder, UnrollSampling
from pyxis.core.actions import ActionStatus, RestorationAction
from pyxis.core.plan import GeometryOp
from pyxis.core.tools import ToolOutcome


class CurvedUnroller:
    """Curved-surface unrolling action with its own monotonicity contract.

    Applicable domain: pages with measurable curved-boundary evidence and a
    surface model (cylinder, cone or general developable) whose normalized fit
    residual is reliable, and whose current plan has no prior non-homography
    geometry op. Within that domain the tool only commits a new plan when the
    candidate strictly lowers the unified restoration target (geometry,
    photometric and content). Flat pages, low-cue pages (no boundary curves),
    unreliable fits and unrepresentable updates report ``not_applicable`` and
    keep the state unchanged. Repeating the action after convergence reports
    ``converged`` with the same plan.
    """

    action = RestorationAction.CURVED

    def __init__(
        self,
        renderer,
        target,
        *,
        config=None,
        convergence_threshold: float = 0.004,
        curved_evidence_threshold: float = 0.004,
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
        self.curved_evidence_threshold = float(curved_evidence_threshold)
        self.max_fit_residual = float(max_fit_residual)
        self._op_builder = UnrollOpBuilder()
        self._cue_extractor = CueExtractor(config)

    def apply(self, state) -> ToolOutcome:
        current_page = self.renderer.render(state.original, state.plan)
        before = self.contract.measure(current_page, state.original)
        curves = BoundaryCurveExtractor(self.config).extract(current_page)
        evidence = 0.0
        if curves is not None:
            evidence = max(
                float(curves.height_sag), float(curves.height_linear_residual)
            )
            if not math.isfinite(evidence):
                evidence = 0.0

        has_unroll = any(
            isinstance(op, GeometryOp) and op.kind != "homography"
            for op in state.plan.geometry_ops()
        )
        if has_unroll:
            if curves is None or evidence <= self.convergence_threshold:
                return ToolOutcome.of(
                    state.plan,
                    ActionStatus.CONVERGED,
                    "already_unrolled",
                    before,
                    before,
                    current_page=current_page,
                    candidate_page=current_page,
                )
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "unroll_not_composable",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )

        if curves is None:
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "no_curved_boundary",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )
        if evidence <= self.curved_evidence_threshold:
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "page_not_curved",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )

        cues = self._cue_extractor.extract(current_page)
        if CreaseEvidenceDetector(self.config).detect(current_page, cues)[
            "crease_detected"
        ]:
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "crease_evidence_requires_crease",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )
        evaluation = SurfaceModelEvaluator(self.config).evaluate(
            current_page, cues=cues, curves=curves
        )
        selection = SurfaceModelSelector(self.config).choose(evaluation)
        if selection.model_name is None:
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                f"no_surface_model:{selection.reason}",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )
        residual = float(selection.residuals.get(selection.model_name, math.inf))
        if not math.isfinite(residual) or residual > self.max_fit_residual:
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                f"model_fit_unreliable:{selection.model_name}:{residual:.4f}",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )

        model = evaluation.models().get(selection.model_name)
        if model is None:
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "no_surface_model:missing",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )
        height, width = current_page.shape[:2]
        inset = float(
            SurfaceModelSettings.from_config(self.config).get("edge_inset_px", 0.5)
        )
        try:
            op = self._op_builder.build(
                selection.model_name, model, curves, width, height, inset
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
        if not UnrollSampling.params_valid(op):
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
                f"curved_unrolled:{selection.model_name}",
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
