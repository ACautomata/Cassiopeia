"""Gymnasium-style environment adapter around the Pyxis restoration session."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pyxis.adapters.degradation import (
    BoundaryDegradationEstimator,
    PhotometricDegradationEstimator,
)
from pyxis.adapters.render import Cv2PageRenderer
from pyxis.adapters.tools.flat import FlatRectificationTool
from pyxis.adapters.tools.photo import PhotometricRestorationTool
from pyxis.core.actions import NUM_ACTIONS, RestorationAction
from pyxis.core.page import PageState
from pyxis.core.session import RestorationSession


class PyxisEnv:
    """Sequential page-restoration environment with fixed-shape observations.

    Observations are a dict of ``preview`` (normalized RGB preview),
    ``action_history`` (one-hot rows for executed actions) and
    ``remaining_steps`` (fraction of the step budget left). ``info`` exposes the
    public restoration report: plan, action history, degradation before/after,
    termination reason and the current final page.
    """

    def __init__(
        self,
        *,
        pages,
        mode: str = "train",
        max_steps: int = 5,
        preview_size: int = 64,
    ):
        self.pages = tuple(np.array(page, dtype=np.uint8, copy=True) for page in pages)
        if not self.pages:
            raise ValueError("PyxisEnv requires at least one page")
        self.max_steps = int(max_steps)
        renderer = Cv2PageRenderer(preview_size=preview_size)
        estimator = BoundaryDegradationEstimator()
        photometric_estimator = PhotometricDegradationEstimator()
        tools = {
            RestorationAction.FLAT: FlatRectificationTool(renderer, estimator),
            RestorationAction.PHOTO: PhotometricRestorationTool(
                renderer, photometric_estimator
            ),
        }
        self.session = RestorationSession(
            renderer=renderer,
            tools=tools,
            max_steps=self.max_steps,
            mode=mode,
        )
        self.observation_space = spaces.Dict(
            {
                "preview": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(int(preview_size), int(preview_size), 3),
                    dtype=np.float32,
                ),
                "action_history": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.max_steps, NUM_ACTIONS),
                    dtype=np.float32,
                ),
                "remaining_steps": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(1,),
                    dtype=np.float32,
                ),
            }
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.state: PageState | None = None

    def reset(self, *, page_index: int = 0):
        state = self.session.reset(self.pages[page_index])
        self.state = state
        final_page = self.session.renderer.render(state.original, state.plan)
        info = {
            "steps_used": state.steps_used,
            "remaining_steps": state.remaining_steps(self.max_steps),
            "action_history": tuple(action.label for action in state.action_history),
            "plan": state.plan.describe(),
            "termination_reason": None,
            "final_page": final_page,
        }
        return self._observation(state), info

    def step(self, action):
        if self.state is None:
            raise RuntimeError("call reset() before step()")
        outcome = self.session.step(self.state, action)
        self.state = outcome.state
        report = outcome.report
        info = {
            "steps_used": outcome.state.steps_used,
            "remaining_steps": outcome.state.remaining_steps(self.max_steps),
            "action_history": tuple(
                executed.label for executed in outcome.state.action_history
            ),
            "plan": outcome.state.plan.describe(),
            "termination_reason": outcome.termination_reason,
            "final_page": outcome.final_page,
            "action": RestorationAction.from_value(action).label,
            "action_status": report.status.value,
            "reason": report.reason,
            "degradation_before": report.degradation_before.as_dict(),
            "degradation_after": report.degradation_after.as_dict(),
        }
        return (
            self._observation(outcome.state),
            outcome.reward,
            outcome.terminated,
            outcome.truncated,
            info,
        )

    def _observation(self, state: PageState) -> dict:
        history = np.zeros((self.max_steps, NUM_ACTIONS), dtype=np.float32)
        for row, action in enumerate(state.action_history[: self.max_steps]):
            history[row, int(action)] = 1.0
        remaining = state.remaining_steps(self.max_steps)
        return {
            "preview": np.array(state.preview, dtype=np.float32, copy=True),
            "action_history": history,
            "remaining_steps": np.array(
                [remaining / self.max_steps], dtype=np.float32
            ),
        }
