"""Restoration use case: reset a page, apply actions, enforce nop/max-step semantics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Mapping

import numpy as np

from pyxis.core.actions import ActionStatus, RestorationAction
from pyxis.core.degradation import RemainingDegradation
from pyxis.core.page import PageState
from pyxis.core.plan import RestorationPlan
from pyxis.core.render import PageRenderer
from pyxis.core.reward import RewardBreakdown, TerminalReward
from pyxis.core.tools import RestorationActionHandler, ToolReport


class SessionMode(StrEnum):
    """Execution mode: training keeps nop as a non-terminal step; inference ends."""

    TRAIN = "train"
    INFERENCE = "inference"


MODES = tuple(mode.value for mode in SessionMode)


@dataclass(frozen=True)
class StepOutcome:
    state: PageState
    reward: float
    terminated: bool
    truncated: bool
    report: ToolReport
    final_page: np.ndarray
    termination_reason: str | None
    reward_breakdown: RewardBreakdown | None = None


class RestorationSession:
    """Orchestrates page state transitions; business rules live on the models."""

    def __init__(
        self,
        *,
        renderer: PageRenderer,
        reward: TerminalReward,
        tools: Mapping[RestorationAction, RestorationActionHandler] | None = None,
        max_steps: int = 5,
        mode: str = SessionMode.TRAIN.value,
    ):
        try:
            resolved_mode = SessionMode(mode)
        except ValueError:
            raise ValueError(
                f"unknown mode {mode!r}; expected one of {MODES}"
            ) from None
        if int(max_steps) <= 0:
            raise ValueError("max_steps must be positive")
        self.renderer = renderer
        self.tools = dict(tools or {})
        self.max_steps = int(max_steps)
        self.mode = resolved_mode
        self.reward = reward
        self._reference: np.ndarray | None = None

    def _tool_for(self, action: RestorationAction) -> RestorationActionHandler:
        tool = self.tools.get(action)
        if tool is None:
            raise ValueError(f"no restoration tool registered for action {action.label!r}")
        return tool

    def reset(
        self,
        original: np.ndarray,
        *,
        reference: np.ndarray | None = None,
    ) -> PageState:
        if self.reward.requires_reference:
            if reference is None:
                raise ValueError("paired terminal reward requires a clean reference page")
            self._reference = np.array(reference, dtype=np.uint8, copy=True)
        else:
            if reference is not None:
                raise ValueError(
                    "unpaired terminal reward does not accept a reference page"
                )
            self._reference = None
        plan = RestorationPlan()
        final_page = self.renderer.render(original, plan)
        preview = self.renderer.preview(final_page)
        return PageState(
            original=original,
            plan=plan,
            preview=preview,
            action_history=(),
            steps_used=0,
        )

    def action_reports(self, state: PageState) -> dict:
        """Public per-action tool reports for the current state without mutating it.

        Used by the greedy baseline and diagnostics: every action stays
        selectable, and each report exposes only the tool's own public status,
        reason, degradation before/after and estimated gain.
        """
        nop_deg = RemainingDegradation()
        reports = {
            RestorationAction.NOP.label: {
                "status": ActionStatus.NO_OP.value,
                "reason": "no_op",
                "degradation_before": nop_deg.as_dict(),
                "degradation_after": nop_deg.as_dict(),
                "estimated_gain": 0.0,
            }
        }
        for action in (
            RestorationAction.FLAT,
            RestorationAction.CURVED,
            RestorationAction.CREASE,
            RestorationAction.PHOTO,
        ):
            report = self._tool_for(action).apply(state).report
            gain = float(
                report.degradation_before.total - report.degradation_after.total
            )
            reports[action.label] = {
                "status": report.status.value,
                "reason": report.reason,
                "degradation_before": report.degradation_before.as_dict(),
                "degradation_after": report.degradation_after.as_dict(),
                "estimated_gain": gain,
            }
        return reports

    def step(self, state: PageState, action) -> StepOutcome:
        action = RestorationAction.from_value(action)
        if action is RestorationAction.NOP:
            new_state = state.with_action(action, state.plan, state.preview)
            deg = RemainingDegradation()
            report = ToolReport(
                status=ActionStatus.NO_OP,
                reason="no_op",
                degradation_before=deg,
                degradation_after=deg,
            )
            terminated = self.mode is SessionMode.INFERENCE
            termination_reason = "nop" if terminated else None
        else:
            outcome = self._tool_for(action).apply(state)
            plan = outcome.plan
            if plan != state.plan:
                final = (
                    outcome.candidate_page
                    if outcome.candidate_page is not None
                    else self.renderer.render(state.original, plan)
                )
                preview = self.renderer.preview(final)
            else:
                final = (
                    outcome.current_page
                    if outcome.current_page is not None
                    else self.renderer.render(state.original, plan)
                )
                preview = state.preview
            new_state = state.with_action(action, plan, preview)
            report = outcome.report
            terminated = False
            termination_reason = None

        truncated = (not terminated) and new_state.steps_used >= self.max_steps
        if truncated:
            termination_reason = "max_steps"
        final_page = (
            final
            if action is not RestorationAction.NOP
            else self.renderer.render(new_state.original, new_state.plan)
        )
        if terminated or truncated:
            breakdown = self.reward.evaluate(
                original=new_state.original,
                final_page=final_page,
                plan=new_state.plan,
                action_history=new_state.action_history,
                steps_used=new_state.steps_used,
                reference=self._reference,
            )
            reward = float(breakdown.total)
        else:
            breakdown = None
            reward = 0.0
        return StepOutcome(
            state=new_state,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            report=report,
            final_page=final_page,
            termination_reason=termination_reason,
            reward_breakdown=breakdown,
        )
