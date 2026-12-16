"""Immutable page state: original page, restoration plan, preview, history, steps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pyxis.core.actions import RestorationAction
from pyxis.core.plan import RestorationPlan


@dataclass(frozen=True)
class PageState:
    """Rich page-state model for one restoration trajectory.

    ``original`` is an immutable copy of the input page. ``preview`` is always
    rebuilt from ``original`` and ``plan``; it is never the canonical input to
    the next action.
    """

    original: np.ndarray
    plan: RestorationPlan
    preview: np.ndarray
    action_history: tuple[RestorationAction, ...] = ()
    steps_used: int = 0

    def __post_init__(self):
        object.__setattr__(self, "original", self._readonly_copy(self.original))
        preview = np.array(self.preview, dtype=np.float32, copy=True)
        preview.setflags(write=False)
        object.__setattr__(self, "preview", preview)

    @staticmethod
    def _readonly_copy(image: np.ndarray) -> np.ndarray:
        arr = np.array(image, dtype=np.uint8, copy=True)
        arr.setflags(write=False)
        return arr

    def with_action(
        self,
        action: RestorationAction,
        plan: RestorationPlan,
        preview: np.ndarray,
    ) -> "PageState":
        return PageState(
            original=self.original,
            plan=plan,
            preview=preview,
            action_history=self.action_history + (action,),
            steps_used=self.steps_used + 1,
        )

    def remaining_steps(self, max_steps: int) -> int:
        return max(0, int(max_steps) - int(self.steps_used))
