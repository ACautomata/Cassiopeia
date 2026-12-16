"""Planar rectification tool adapter: monotonic homography composition."""

from __future__ import annotations

import numpy as np

from cassiopeia.geom.homography import (
    detect_page_boundary,
    homography_from_points,
    order_quad,
)
from pyxis.core.actions import ActionStatus, RestorationAction
from pyxis.core.plan import GeometryOp
from pyxis.core.tools import ToolOutcome, ToolReport


class FlatRectificationTool:
    """Planar rectification action with its own monotonicity contract.

    Applicable domain: pages with a detectable, straight-sided page-boundary
    quad (quad residual below ``max_boundary_residual``) that is not already
    aligned with the output frame. Curved/creased boundaries are outside this
    domain and report ``not_applicable``. Within that domain the tool only
    commits a new plan when the candidate strictly lowers remaining geometric
    degradation. Already-rectified pages report ``converged``; pages without a
    usable boundary report ``not_applicable`` and keep the state unchanged.
    """

    action = RestorationAction.FLAT

    def __init__(
        self,
        renderer,
        estimator,
        *,
        config=None,
        convergence_threshold: float = 0.01,
        min_improvement: float = 1e-4,
        max_boundary_residual: float = 0.01,
    ):
        self.renderer = renderer
        self.estimator = estimator
        self.config = config
        self.convergence_threshold = float(convergence_threshold)
        self.min_improvement = float(min_improvement)
        self.max_boundary_residual = float(max_boundary_residual)

    def apply(self, state) -> ToolOutcome:
        current_page = self.renderer.render(state.original, state.plan)
        before = self.estimator.estimate(current_page)
        boundary = detect_page_boundary(current_page, self.config)

        if not boundary.found or boundary.quad is None:
            if state.plan.has_geometry():
                status = ActionStatus.CONVERGED
                reason = "already_rectified"
            else:
                status = ActionStatus.NOT_APPLICABLE
                reason = f"no_page_boundary:{boundary.reason}"
            return ToolOutcome(
                state.plan,
                ToolReport(status=status, reason=reason, degradation_before=before, degradation_after=before),
            )

        if boundary.residual is not None and boundary.residual > self.max_boundary_residual:
            return ToolOutcome(
                state.plan,
                ToolReport(
                    status=ActionStatus.NOT_APPLICABLE,
                    reason=f"boundary_not_planar:residual={boundary.residual:.4f}",
                    degradation_before=before,
                    degradation_after=before,
                ),
            )

        height, width = current_page.shape[:2]
        quad = order_quad(boundary.quad)
        frame = np.array(
            [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]], dtype=float
        )
        deviation = float(
            np.mean(np.linalg.norm(quad - frame, axis=1)) / np.hypot(width, height)
        )
        if deviation <= self.convergence_threshold:
            return ToolOutcome(
                state.plan,
                ToolReport(
                    status=ActionStatus.CONVERGED,
                    reason="already_rectified",
                    degradation_before=before,
                    degradation_after=before,
                ),
            )

        # Same array-coordinate convention as cassiopeia.geom.homography.rectify_flat.
        src = quad - 0.5
        dst = frame - 0.5
        step_matrix = homography_from_points(src, dst)
        candidate_plan = state.plan.append(GeometryOp.homography(step_matrix))
        candidate_page = self.renderer.render(state.original, candidate_plan)
        after = self.estimator.estimate(candidate_page)

        if after.improved_over(before, self.min_improvement):
            return ToolOutcome(
                candidate_plan,
                ToolReport(
                    status=ActionStatus.IMPROVED,
                    reason="planar_rectified",
                    degradation_before=before,
                    degradation_after=after,
                ),
            )
        return ToolOutcome(
            state.plan,
            ToolReport(
                status=ActionStatus.NOT_APPLICABLE,
                reason="no_reliable_improvement",
                degradation_before=before,
                degradation_after=after,
            ),
        )
