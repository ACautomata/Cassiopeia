"""Policy protocol consumed by evaluation and inference."""

from __future__ import annotations

from typing import Mapping, Protocol

import numpy as np


class Policy(Protocol):
    """Selects a discrete restoration action from a Pyxis observation dict.

    Implementations accept the observation returned by ``PyxisEnv`` (keys
    ``preview``, ``action_history`` and ``remaining_steps``) and return an
    integer action index in ``[0, 5)``. Evaluation should call
    ``select_action(observation, deterministic=True)``.
    """

    def select_action(
        self,
        observation: Mapping[str, np.ndarray],
        *,
        deterministic: bool = False,
    ) -> int: ...
