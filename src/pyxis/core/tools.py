"""Restoration tool contract: tools own monotonicity, environment never rolls back."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pyxis.core.actions import ActionStatus, RestorationAction
from pyxis.core.degradation import RemainingDegradation
from pyxis.core.page import PageState
from pyxis.core.plan import RestorationPlan


@dataclass(frozen=True)
class ToolReport:
    status: ActionStatus
    reason: str
    degradation_before: RemainingDegradation
    degradation_after: RemainingDegradation


@dataclass(frozen=True)
class ToolOutcome:
    plan: RestorationPlan
    report: ToolReport

    @classmethod
    def of(
        cls,
        plan: RestorationPlan,
        status: ActionStatus,
        reason: str,
        before: RemainingDegradation,
        after: RemainingDegradation,
    ) -> "ToolOutcome":
        return cls(
            plan,
            ToolReport(
                status=status,
                reason=reason,
                degradation_before=before,
                degradation_after=after,
            ),
        )


class RestorationActionHandler(Protocol):
    action: RestorationAction

    def apply(self, state: PageState) -> ToolOutcome: ...
