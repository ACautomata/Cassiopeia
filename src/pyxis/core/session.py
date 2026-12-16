"""Restoration use case: reset a page, apply actions, enforce nop/max-step semantics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from pyxis.core.actions import ActionStatus, RestorationAction
from pyxis.core.degradation import RemainingDegradation
from pyxis.core.page import PageState
from pyxis.core.plan import RestorationPlan
from pyxis.core.render import PageRenderer
from pyxis.core.reward import RewardBreakdown, TerminalReward, ZeroTerminalReward
from pyxis.core.tools import RestorationTool, ToolReport, UnavailableTool

MODES = ("train", "inference")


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
        tools: Mapping[RestorationAction, RestorationTool] | None = None,
        max_steps: int = 5,
        mode: str = "train",
        reward: TerminalReward | None = None,
    ):
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        if int(max_steps) <= 0:
            raise ValueError("max_steps must be positive")
        self.renderer = renderer
        self.tools = dict(tools or {})
        self.max_steps = int(max_steps)
        self.mode = mode
        self.reward = reward if reward is not None else ZeroTerminalReward()
        self._reference: np.ndarray | None = None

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
            terminated = self.mode == "inference"
            termination_reason = "nop" if terminated else None
        else:
            tool = self.tools.get(action) or UnavailableTool(action)
            outcome = tool.apply(state)
            plan = outcome.plan
            if plan != state.plan:
                final = self.renderer.render(state.original, plan)
                preview = self.renderer.preview(final)
            else:
                preview = state.preview
            new_state = state.with_action(action, plan, preview)
            report = outcome.report
            terminated = False
            termination_reason = None

        truncated = (not terminated) and new_state.steps_used >= self.max_steps
        if truncated:
            termination_reason = "max_steps"
        final_page = self.renderer.render(new_state.original, new_state.plan)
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
