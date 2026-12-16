"""Terminal reward interface (reward implementations arrive in later tickets)."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from pyxis.core.actions import RestorationAction
from pyxis.core.plan import RestorationPlan


class TerminalReward(Protocol):
    def terminal_reward(
        self,
        *,
        original: np.ndarray,
        final_page: np.ndarray,
        plan: RestorationPlan,
        action_history: tuple[RestorationAction, ...],
        steps_used: int,
    ) -> float: ...


class ZeroTerminalReward:
    """Placeholder terminal reward for the minimal environment slice."""

    def terminal_reward(self, **kwargs) -> float:
        return 0.0
