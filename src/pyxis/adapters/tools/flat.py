"""Planar rectification tool adapter: monotonic homography composition."""

from __future__ import annotations

import numpy as np

from cassiopeia.geom.homography import (
    PageBoundaryDetector,
    PageQuad,
    PlanarHomography,
)
from pyxis.adapters.tools.contract import ToolContract
from pyxis.core.actions import ActionStatus, RestorationAction
from pyxis.core.plan import GeometryOp
from pyxis.core.tools import ToolOutcome


class FlatRectifier:
    """Planar rectification action with its own monotonicity contract.

    Applicable domain: pages with a detectable, straight-sided page-boundary
    quad (quad residual below ``max_boundary_residual``) that is not already
    aligned with the output frame. Curved/creased boundaries are outside this
    domain and report ``not_applicable``. Within that domain the tool only
    commits a new plan when the candidate strictly lowers the unified
    restoration target (geometry, photometric and content). Already-rectified
    pages report ``converged``; pages without a usable boundary report
    ``not_applicable`` and keep the state unchanged.
    """

    action = RestorationAction.FLAT

    def __init__(
        self,
        renderer,
        target,
        *,
        config=None,
        convergence_threshold: float = 0.01,
        min_improvement: float = 1e-4,
        max_boundary_residual: float = 0.01,
        content_limit: float = 0.05,
    ):
        self.renderer = renderer
        self.contract = ToolContract(
            target, min_improvement=min_improvement, content_limit=content_limit
        )
        self.config = config
        self.convergence_threshold = float(convergence_threshold)
        self.max_boundary_residual = float(max_boundary_residual)

    def apply(self, state) -> ToolOutcome:
        current_page = self.renderer.render(state.original, state.plan)
        before = self.contract.measure(current_page, state.original)
        boundary = PageBoundaryDetector(self.config).detect(current_page)

        if not boundary.found or boundary.quad is None:
            if state.plan.has_geometry():
                status = ActionStatus.CONVERGED
                reason = "already_rectified"
            else:
                status = ActionStatus.NOT_APPLICABLE
                reason = f"no_page_boundary:{boundary.reason}"
            return ToolOutcome.of(
                state.plan,
                status,
                reason,
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )

        if boundary.residual is not None and boundary.residual > self.max_boundary_residual:
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                f"boundary_not_planar:residual={boundary.residual:.4f}",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )

        height, width = current_page.shape[:2]
        quad = PageQuad.from_points(boundary.quad).corners
        frame = np.array(
            [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]], dtype=float
        )
        deviation = float(
            np.mean(np.linalg.norm(quad - frame, axis=1)) / np.hypot(width, height)
        )
        if deviation <= self.convergence_threshold:
            return ToolOutcome.of(
                state.plan,
                ActionStatus.CONVERGED,
                "already_rectified",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )

        # Same array-coordinate convention as cassiopeia.geom.homography.rectify_flat.
        src = quad - 0.5
        dst = frame - 0.5
        step_matrix = PlanarHomography.from_points(src, dst).matrix
        candidate_plan = state.plan.append(GeometryOp.homography(step_matrix))
        candidate_page = self.renderer.render(state.original, candidate_plan)
        after = self.contract.measure(candidate_page, state.original)

        accepted, decision_reason = self.contract.decide(before, after)
        if accepted:
            return ToolOutcome.of(
                candidate_plan,
                ActionStatus.IMPROVED,
                "planar_rectified",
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
