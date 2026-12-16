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


class RestorationTool(Protocol):
    action: RestorationAction

    def apply(self, state: PageState) -> ToolOutcome: ...


class UnavailableTool:
    """Placeholder tool for actions not implemented in this slice."""

    def __init__(self, action: RestorationAction, reason: str = "action_not_implemented"):
        self.action = action
        self.reason = reason

    def apply(self, state: PageState) -> ToolOutcome:
        from pyxis.core.degradation import RemainingDegradation

        deg = RemainingDegradation()
        return ToolOutcome(
            plan=state.plan,
            report=ToolReport(
                status=ActionStatus.NOT_APPLICABLE,
                reason=self.reason,
                degradation_before=deg,
                degradation_after=deg,
            ),
        )
