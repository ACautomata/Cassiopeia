"""Curved-surface unrolling tool adapter: monotonic isometric unroll."""

from __future__ import annotations

import math

import cv2
import numpy as np

from cassiopeia.geom.models import (
    choose_surface_model,
    evaluate_surface_models,
    model_cfg,
)
from cassiopeia.geom.unroll import extract_boundary_curves
from pyxis.adapters.unroll import build_unroll_op, unroll_params_valid
from pyxis.core.actions import ActionStatus, RestorationAction
from pyxis.core.plan import GeometryOp
from pyxis.core.tools import ToolOutcome, ToolReport


class CurvedUnrollTool:
    """Curved-surface unrolling action with its own monotonicity contract.

    Applicable domain: pages with measurable curved-boundary evidence and a
    surface model (cylinder, cone or general developable) whose normalized fit
    residual is reliable, and whose current plan has no prior non-homography
    geometry op. Within that domain the tool only commits a new plan when the
    candidate strictly lowers remaining geometric degradation. Flat pages,
    low-cue pages (no boundary curves), unreliable fits and unrepresentable
    updates report ``not_applicable`` and keep the state unchanged. Repeating
    the action after convergence reports ``converged`` with the same plan.
    """

    action = RestorationAction.CURVED

    def __init__(
        self,
        renderer,
        estimator,
        *,
        config=None,
        convergence_threshold: float = 0.004,
        curved_evidence_threshold: float = 0.004,
        min_improvement: float = 1e-4,
        max_fit_residual: float = 0.01,
        min_content_ratio: float = 0.5,
    ):
        self.renderer = renderer
        self.estimator = estimator
        self.config = config
        self.convergence_threshold = float(convergence_threshold)
        self.curved_evidence_threshold = float(curved_evidence_threshold)
        self.min_improvement = float(min_improvement)
        self.max_fit_residual = float(max_fit_residual)
        self.min_content_ratio = float(min_content_ratio)

    @staticmethod
    def _content_energy(page: np.ndarray) -> float:
        gray = cv2.cvtColor(
            np.ascontiguousarray(page[:, :, :3]), cv2.COLOR_RGB2GRAY
        ).astype(np.float64)
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        return float(np.hypot(gx, gy).mean())

    def _report(self, plan, status, reason, before, after):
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
        curves = extract_boundary_curves(current_page, self.config)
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
                return self._report(
                    state.plan, ActionStatus.CONVERGED, "already_unrolled", before, before
                )
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "unroll_not_composable",
                before,
                before,
            )

        if curves is None:
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "no_curved_boundary",
                before,
                before,
            )
        if evidence <= self.curved_evidence_threshold:
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "page_not_curved",
                before,
                before,
            )

        evaluation = evaluate_surface_models(
            current_page, self.config, curves=curves
        )
        selection = choose_surface_model(evaluation, self.config)
        if selection.model_name is None:
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                f"no_surface_model:{selection.reason}",
                before,
                before,
            )
        residual = float(selection.residuals.get(selection.model_name, math.inf))
        if not math.isfinite(residual) or residual > self.max_fit_residual:
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                f"model_fit_unreliable:{selection.model_name}:{residual:.4f}",
                before,
                before,
            )

        model = evaluation.models().get(selection.model_name)
        if model is None:
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "no_surface_model:missing",
                before,
                before,
            )
        height, width = current_page.shape[:2]
        inset = float(model_cfg(self.config).get("edge_inset_px", 0.5))
        try:
            op = build_unroll_op(
                selection.model_name, model, curves, width, height, inset
            )
        except Exception:
            return self._report(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "unrepresentable_update",
                before,
                before,
            )
        if not unroll_params_valid(op):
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
                f"curved_unrolled:{selection.model_name}",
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
