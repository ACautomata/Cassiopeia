"""Photometric restoration tool adapter with monotonicity and content contract."""

from __future__ import annotations

from pyxis.adapters.photometric import (
    DEFAULTS,
    ContentPenaltyMeasure,
    PageRegionMask,
    PhotometricOps,
)
from pyxis.adapters.tools.contract import ToolContract
from pyxis.core.actions import ActionStatus, RestorationAction
from pyxis.core.tools import ToolOutcome


class PhotometricRestorationActionHandler:
    """Photometric action: improves estimable photometric degradation only.

    Applicable domain: document pages with an estimable paper background. The
    tool never changes geometry, never reads a clean reference, and only
    commits a candidate plan when it strictly lowers the unified restoration
    target (geometry, photometric and content) while keeping the
    content-preservation penalty within limit. Clean or already-processed
    pages report ``converged``; pages outside the domain or candidates that
    would harm content report ``not_applicable`` and return the original plan
    unchanged.
    """

    action = RestorationAction.PHOTO

    def __init__(
        self,
        renderer,
        estimator,
        target,
        *,
        config=None,
        convergence_threshold: float = 0.05,
        min_improvement: float = 1e-3,
        content_limit: float = DEFAULTS["content_limit"],
    ):
        self.renderer = renderer
        self.estimator = estimator
        self.contract = ToolContract(
            target, min_improvement=min_improvement, content_limit=content_limit
        )
        self.config = config
        self.convergence_threshold = float(convergence_threshold)
        self._content_measure = ContentPenaltyMeasure()

    def _candidate_ops(self, parts: dict):
        ops = []
        if (
            parts["unevenness"] > self._threshold("unevenness_threshold")
            or parts["paper"] > self._threshold("paper_threshold")
        ):
            ops.append(PhotometricOps.illumination_flatten())
        if parts["noise"] > self._threshold("noise_threshold"):
            ops.append(PhotometricOps.denoise())
        if parts["contrast"] > self._threshold("contrast_threshold"):
            ops.append(PhotometricOps.contrast_stretch())
        return ops

    def _threshold(self, key: str) -> float:
        if self.config and key in self.config:
            return float(self.config[key])
        return float(DEFAULTS[key])

    def apply(self, state) -> ToolOutcome:
        current_page = self.renderer.render(state.original, state.plan)
        region_mask = PageRegionMask.of(current_page, self.config)
        parts = self.estimator.components(current_page)
        before = self.contract.measure(current_page, state.original)

        if not parts.get("applicable", True):
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "no_estimable_paper_background",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )

        if before.photometric <= self.convergence_threshold:
            reason = "already_processed" if state.plan.has_photometric() else "already_clean"
            return ToolOutcome.of(
                state.plan,
                ActionStatus.CONVERGED,
                reason,
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )

        needed = self._candidate_ops(parts)
        if not needed:
            return ToolOutcome.of(
                state.plan,
                ActionStatus.NOT_APPLICABLE,
                "no_supported_photometric_degradation",
                before,
                before,
                current_page=current_page,
                candidate_page=current_page,
            )

        candidates = [needed]
        without_denoise = [op for op in needed if op.kind != "denoise"]
        if without_denoise and len(without_denoise) < len(needed):
            candidates.append(without_denoise)
        for op in needed:
            candidates.append([op])

        content_limit = self._threshold("candidate_content_limit")
        best_after = None
        best_penalty = 0.0
        content_blocked = False
        for ops in candidates:
            candidate_plan = state.plan
            for op in ops:
                candidate_plan = candidate_plan.append(op)
            candidate_page = self.renderer.render(state.original, candidate_plan)
            penalty = self._content_measure.penalty(
                current_page, candidate_page, region_mask=region_mask, config=self.config
            )
            after = self.contract.measure(candidate_page, state.original)
            if best_after is None or after.total < best_after.total:
                best_after = after
                best_penalty = float(penalty)
            if penalty > content_limit:
                content_blocked = True
                continue
            accepted, _decision_reason = self.contract.decide(before, after)
            if accepted:
                return ToolOutcome.of(
                    candidate_plan,
                    ActionStatus.IMPROVED,
                    "photometric_restored",
                    before,
                    after,
                    current_page=current_page,
                    candidate_page=candidate_page,
                )

        reason = (
            "content_preservation_violated"
            if content_blocked and best_penalty > content_limit
            else "no_reliable_improvement"
        )
        return ToolOutcome.of(
            state.plan,
            ActionStatus.NOT_APPLICABLE,
            reason,
            before,
            before,
            current_page=current_page,
            candidate_page=current_page,
        )
