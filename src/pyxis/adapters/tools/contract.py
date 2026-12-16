"""Shared monotonicity gate for restoration tools on the unified target."""

from __future__ import annotations

from pyxis.adapters.degradation import RestorationTarget
from pyxis.core.degradation import RemainingDegradation


class ToolContract:
    """Evaluate candidates against the unified restoration target.

    A candidate is committed only when it strictly lowers total remaining
    degradation (geometry + photometric + content) and does not increase the
    content-preservation penalty beyond the allowed tolerance.
    """

    def __init__(
        self,
        target: RestorationTarget,
        *,
        min_improvement: float = 1e-4,
        content_limit: float = 0.05,
    ):
        self.target = target
        self.min_improvement = float(min_improvement)
        self.content_limit = float(content_limit)

    def measure(self, page, original) -> RemainingDegradation:
        return self.target.measure(page, original=original)

    def decide(
        self, before: RemainingDegradation, after: RemainingDegradation
    ) -> tuple[bool, str]:
        if after.content > before.content + self.content_limit:
            return False, "content_not_preserved"
        if after.improved_over(before, self.min_improvement):
            return True, "improved"
        return False, "no_reliable_improvement"
