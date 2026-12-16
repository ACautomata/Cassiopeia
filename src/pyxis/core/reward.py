"""Terminal restoration reward interface and reward models.

Rewards are settled only on the terminal transition. They share one interface
so the environment can select paired or unpaired scoring per trajectory; a
single trajectory never mixes the two.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol

import numpy as np

from pyxis.core.actions import RestorationAction
from pyxis.core.degradation import RemainingDegradation
from pyxis.core.plan import RestorationPlan


@dataclass(frozen=True)
class RewardBreakdown:
    """Terminal reward split into quality gain, step cost and named components."""

    total: float
    quality_gain: float
    step_cost: float
    components: Mapping[str, float]

    def as_dict(self) -> dict:
        out = {
            "total": float(self.total),
            "quality_gain": float(self.quality_gain),
            "step_cost": float(self.step_cost),
        }
        out.update({str(key): float(value) for key, value in self.components.items()})
        return out


class TerminalReward(Protocol):
    requires_reference: bool

    def evaluate(
        self,
        *,
        original: np.ndarray,
        final_page: np.ndarray,
        plan: RestorationPlan,
        action_history: tuple[RestorationAction, ...],
        steps_used: int,
        reference: np.ndarray | None = None,
    ) -> RewardBreakdown: ...


@dataclass(frozen=True)
class PairedPageError:
    """Paired page error in the unified reference coordinate system."""

    geometry: float
    content: float
    canvas: float = 0.0

    @property
    def total(self) -> float:
        return float(self.geometry + self.content + self.canvas)


class PairedPageErrorMetric(Protocol):
    """Measures candidate-vs-reference error in the reference coordinate frame."""

    def error(self, candidate: np.ndarray, reference: np.ndarray) -> PairedPageError: ...


class UnpairedDegradationEstimator(Protocol):
    """Estimates remaining restoration degradation without a clean reference."""

    def estimate(
        self,
        page: np.ndarray,
        *,
        original: np.ndarray | None = None,
    ) -> RemainingDegradation: ...


class ZeroTerminalReward:
    """Placeholder terminal reward for the minimal environment slice."""

    requires_reference = False

    def evaluate(self, **kwargs) -> RewardBreakdown:
        return RewardBreakdown(
            total=0.0, quality_gain=0.0, step_cost=0.0, components={}
        )

    def terminal_reward(self, **kwargs) -> float:
        return 0.0


class UnpairedTerminalReward:
    """Terminal reward from estimated remaining degradation, no clean reference.

    Quality gain is the drop in estimated total degradation (geometry,
    photometric and content-preservation components) between the original and
    final page. Every action, including no-op, pays the same step cost.
    """

    requires_reference = False

    def __init__(
        self,
        estimator: UnpairedDegradationEstimator,
        *,
        step_cost: float = 0.0,
    ):
        if float(step_cost) < 0.0:
            raise ValueError("step_cost must be non-negative")
        self.estimator = estimator
        self.step_cost = float(step_cost)

    def evaluate(
        self,
        *,
        original: np.ndarray,
        final_page: np.ndarray,
        plan: RestorationPlan,
        action_history: tuple[RestorationAction, ...],
        steps_used: int,
        reference: np.ndarray | None = None,
    ) -> RewardBreakdown:
        if reference is not None:
            raise ValueError("unpaired terminal reward does not accept a reference page")
        before = self.estimator.estimate(original, original=original)
        after = self.estimator.estimate(final_page, original=original)
        quality_gain = float(before.total - after.total)
        cost = self.step_cost * int(steps_used)
        components = {
            "geometry_gain": float(before.geometry - after.geometry),
            "photometric_gain": float(before.photometric - after.photometric),
            "content_penalty": float(after.content - before.content),
        }
        return RewardBreakdown(
            total=quality_gain - cost,
            quality_gain=quality_gain,
            step_cost=cost,
            components=components,
        )

    def terminal_reward(self, **kwargs) -> float:
        return self.evaluate(**kwargs).total


class PairedTerminalReward:
    """Terminal reward comparing original and final pages to a clean reference.

    Both pages are scored in the reference coordinate system by geometry,
    content/structure and canvas terms. Cropping, changing canvas size, erasing
    text or blurring therefore raises error instead of yielding a positive
    reward. The reference is only passed to this terminal scorer.
    """

    requires_reference = True

    def __init__(self, metric: PairedPageErrorMetric, *, step_cost: float = 0.0):
        if float(step_cost) < 0.0:
            raise ValueError("step_cost must be non-negative")
        self.metric = metric
        self.step_cost = float(step_cost)

    def evaluate(
        self,
        *,
        original: np.ndarray,
        final_page: np.ndarray,
        plan: RestorationPlan,
        action_history: tuple[RestorationAction, ...],
        steps_used: int,
        reference: np.ndarray | None = None,
    ) -> RewardBreakdown:
        if reference is None:
            raise ValueError("paired terminal reward requires a clean reference page")
        before = self.metric.error(original, reference)
        after = self.metric.error(final_page, reference)
        quality_gain = float(before.total - after.total)
        cost = self.step_cost * int(steps_used)
        components = {
            "original_geometry_error": float(before.geometry),
            "original_content_error": float(before.content),
            "original_canvas_error": float(before.canvas),
            "final_geometry_error": float(after.geometry),
            "final_content_error": float(after.content),
            "final_canvas_error": float(after.canvas),
            "geometry_gain": float(before.geometry - after.geometry),
            "content_gain": float(before.content - after.content),
            "canvas_gain": float(before.canvas - after.canvas),
        }
        return RewardBreakdown(
            total=quality_gain - cost,
            quality_gain=quality_gain,
            step_cost=cost,
            components=components,
        )

    def terminal_reward(self, **kwargs) -> float:
        return self.evaluate(**kwargs).total
