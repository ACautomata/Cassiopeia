"""Policy protocol and reference baselines for restoration action selection.

Policies choose one of the five discrete restoration actions from the public
observation and public environment info. Greedy selection only reads the public
tool reports (``info["action_reports"]``), never a clean reference page or
hidden truth. Checkpoint policies implement the same ``act`` interface.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from pyxis.core.actions import ACTION_LABELS, NUM_ACTIONS, RestorationAction

DEFAULT_FIXED_ORDER = ("flat", "curved", "crease", "photo")
BASELINE_POLICY_TYPES = ("fixed_order", "random", "greedy")


class Policy(Protocol):
    """Common interface shared by baseline, checkpoint and PPO policies."""

    name: str
    needs_action_reports: bool

    def act(self, observation, info) -> int: ...


class FixedOrderPolicy:
    """Apply a fixed sequence of repair actions, then stop with ``nop``."""

    name = "fixed_order"
    needs_action_reports = False

    def __init__(self, actions=DEFAULT_FIXED_ORDER):
        self.actions = tuple(RestorationAction.from_value(action) for action in actions)

    def act(self, observation, info) -> int:
        step = int(info.get("steps_used", 0))
        if step < len(self.actions):
            return int(self.actions[step])
        return int(RestorationAction.NOP)


class UniformRandomPolicy:
    """Uniformly sample one of the five actions with a deterministic seed."""

    name = "random"
    needs_action_reports = False

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

    def act(self, observation, info) -> int:
        return int(self._rng.integers(0, NUM_ACTIONS))


class GreedyPolicy:
    """Pick the action with the largest public estimated restoration gain.

    Only ``improved`` tool reports with a positive estimated gain are eligible;
    when no action reports an improvement the policy stops with ``nop``. Ties
    resolve in the fixed action order so the baseline is deterministic.
    """

    name = "greedy"
    needs_action_reports = True

    def act(self, observation, info) -> int:
        reports = info.get("action_reports") or {}
        best_action = RestorationAction.NOP
        best_gain = 0.0
        for action in (
            RestorationAction.FLAT,
            RestorationAction.CURVED,
            RestorationAction.CREASE,
            RestorationAction.PHOTO,
        ):
            report = reports.get(action.label)
            if not isinstance(report, dict):
                continue
            if report.get("status") != "improved":
                continue
            gain = float(report.get("estimated_gain", 0.0))
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_action = action
        return int(best_action)


class BaselinePolicyFactory:
    """Construct one of the three reference baseline policies."""

    def create(self, policy_type: str, *, seed: int = 0) -> Policy:
        if policy_type == "fixed_order":
            return FixedOrderPolicy()
        if policy_type == "random":
            return UniformRandomPolicy(seed=seed)
        if policy_type == "greedy":
            return GreedyPolicy()
        raise ValueError(
            f"unknown policy {policy_type!r}; expected one of {BASELINE_POLICY_TYPES}"
        )


__all__ = [
    "ACTION_LABELS",
    "BASELINE_POLICY_TYPES",
    "BaselinePolicyFactory",
    "FixedOrderPolicy",
    "GreedyPolicy",
    "Policy",
    "UniformRandomPolicy",
]
