"""Photometric restoration tool adapter with monotonicity and content contract."""

from __future__ import annotations

from pyxis.adapters.photometric import (
    content_penalty,
    op_contrast_stretch,
    op_denoise,
    op_illumination_flatten,
    page_region_mask,
)
from pyxis.core.actions import ActionStatus, RestorationAction
from pyxis.core.degradation import RemainingDegradation
from pyxis.core.tools import ToolOutcome, ToolReport


class PhotometricRestorationTool:
    """Photometric action: improves estimable photometric degradation only.

    Applicable domain: document pages with an estimable paper background. The
    tool never changes geometry, never reads a clean reference, and only
    commits a candidate plan when it strictly lowers total remaining
    degradation while keeping the content-preservation penalty within limit.
    Clean or already-processed pages report ``converged``; pages outside the
    domain or candidates that would harm content report ``not_applicable`` and
    return the original plan unchanged.
    """

    action = RestorationAction.PHOTO

    def __init__(
        self,
        renderer,
        estimator,
        *,
        config=None,
        convergence_threshold: float = 0.05,
        min_improvement: float = 1e-3,
    ):
        self.renderer = renderer
        self.estimator = estimator
        self.config = config
        self.convergence_threshold = float(convergence_threshold)
        self.min_improvement = float(min_improvement)

    def _candidate_ops(self, parts: dict):
        ops = []
        if (
            parts["unevenness"] > self._threshold("unevenness_threshold", 0.04)
            or parts["paper"] > self._threshold("paper_threshold", 0.04)
        ):
            ops.append(op_illumination_flatten())
        if parts["noise"] > self._threshold("noise_threshold", 0.012):
            ops.append(op_denoise())
        if parts["contrast"] > self._threshold("contrast_threshold", 0.04):
            ops.append(op_contrast_stretch())
        return ops

    def _threshold(self, key: str, default: float) -> float:
        if self.config and key in self.config:
            return float(self.config[key])
        return float(default)

    def apply(self, state) -> ToolOutcome:
        current_page = self.renderer.render(state.original, state.plan)
        region_mask = page_region_mask(current_page, self.config)
        parts = self.estimator.components(current_page)
        before = RemainingDegradation(photometric=float(parts["total"]))

        if not parts.get("applicable", True):
            return ToolOutcome(
                state.plan,
                ToolReport(
                    status=ActionStatus.NOT_APPLICABLE,
                    reason="no_estimable_paper_background",
                    degradation_before=before,
                    degradation_after=before,
                ),
            )

        if before.photometric <= self.convergence_threshold:
            reason = "already_processed" if state.plan.has_photometric() else "already_clean"
            return ToolOutcome(
                state.plan,
                ToolReport(
                    status=ActionStatus.CONVERGED,
                    reason=reason,
                    degradation_before=before,
                    degradation_after=before,
                ),
            )

        needed = self._candidate_ops(parts)
        if not needed:
            return ToolOutcome(
                state.plan,
                ToolReport(
                    status=ActionStatus.NOT_APPLICABLE,
                    reason="no_supported_photometric_degradation",
                    degradation_before=before,
                    degradation_after=before,
                ),
            )

        candidates = [needed]
        without_denoise = [op for op in needed if op.kind != "denoise"]
        if without_denoise and len(without_denoise) < len(needed):
            candidates.append(without_denoise)
        for op in needed:
            candidates.append([op])

        content_limit = self._threshold("content_limit", 0.02)
        best_after = None
        content_blocked = False
        for ops in candidates:
            candidate_plan = state.plan
            for op in ops:
                candidate_plan = candidate_plan.append(op)
            candidate_page = self.renderer.render(state.original, candidate_plan)
            candidate_parts = self.estimator.components(candidate_page)
            penalty = content_penalty(
                current_page, candidate_page, region_mask=region_mask, config=self.config
            )
            after = RemainingDegradation(
                photometric=float(candidate_parts["total"]), content=float(penalty)
            )
            if best_after is None or after.total < best_after.total:
                best_after = after
            if penalty > content_limit:
                content_blocked = True
                continue
            if after.improved_over(before, self.min_improvement):
                return ToolOutcome(
                    candidate_plan,
                    ToolReport(
                        status=ActionStatus.IMPROVED,
                        reason="photometric_restored",
                        degradation_before=before,
                        degradation_after=after,
                    ),
                )

        reason = (
            "content_preservation_violated"
            if content_blocked and best_after is not None and best_after.content > content_limit
            else "no_reliable_improvement"
        )
        return ToolOutcome(
            state.plan,
            ToolReport(
                status=ActionStatus.NOT_APPLICABLE,
                reason=reason,
                degradation_before=before,
                degradation_after=best_after if best_after is not None else before,
            ),
        )
