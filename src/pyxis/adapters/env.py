"""Gymnasium-style environment adapter around the Pyxis restoration session.

This module is an outer adapter (composition root): it wires the inner core
session to concrete tool, renderer and reward adapters. The public import path
``pyxis.env.PyxisEnv`` re-exports this class.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pyxis.adapters.datasets import PreparedSampleLoader
from pyxis.adapters.degradation import (
    PhotometricDegradationEstimator,
    RestorationTarget,
)
from pyxis.adapters.render import Cv2PageRenderer
from pyxis.adapters.reward import PairedPageErrorMetric, UnpairedDegradationEstimator
from pyxis.adapters.tools.crease import CreaseRectifier
from pyxis.adapters.tools.curved import CurvedUnroller
from pyxis.adapters.tools.flat import FlatRectifier
from pyxis.adapters.tools.photo import PhotometricRestorationActionHandler
from pyxis.core.actions import NUM_ACTIONS, RestorationAction
from pyxis.core.data import Split
from pyxis.core.page import PageState
from pyxis.core.reward import (
    PairedTerminalReward,
    RewardMode,
    UnpairedTerminalReward,
)
from pyxis.core.session import RestorationSession, SessionMode

REWARD_MODES = tuple(mode.value for mode in RewardMode)
MODES = tuple(mode.value for mode in SessionMode)


class PyxisEnv:
    """Sequential page-restoration environment with fixed-shape observations.

    Observations are a dict of ``preview`` (normalized RGB preview),
    ``action_history`` (one-hot rows for executed actions) and
    ``remaining_steps`` (fraction of the step budget left). ``info`` exposes the
    public restoration report: plan, action history, degradation before/after,
    termination reason and the current final page.

    In unpaired reward mode the environment rejects any data entry that carries
    a clean reference page, so reference isolation is enforced at the interface
    layer rather than only by training callers.
    """

    def __init__(
        self,
        *,
        pages=None,
        samples=None,
        mode: str = SessionMode.TRAIN.value,
        max_steps: int = 5,
        preview_size: int = 64,
        reward_mode: str = RewardMode.UNPAIRED.value,
        references=None,
        step_cost: float = 0.0,
        tools=None,
        renderer=None,
    ):
        try:
            resolved_reward_mode = RewardMode(reward_mode)
        except ValueError:
            raise ValueError(
                f"unknown reward_mode {reward_mode!r}; expected one of {REWARD_MODES}"
            ) from None
        try:
            SessionMode(mode)
        except ValueError:
            raise ValueError(
                f"unknown mode {mode!r}; expected one of {MODES}"
            ) from None
        if (pages is None) == (samples is None):
            raise ValueError("PyxisEnv requires exactly one of pages or samples")
        if samples is not None:
            self.samples = tuple(samples)
            if not self.samples:
                raise ValueError("PyxisEnv requires at least one sample")
            if mode == SessionMode.TRAIN.value:
                for sample in self.samples:
                    if sample.split is Split.TEST or sample.frozen:
                        raise ValueError(
                            f"sample {sample.id!r} belongs to the frozen test split "
                            "and cannot be used for training"
                        )
            entries = tuple(self.samples)
        else:
            self.samples = None
            entries = tuple(pages)
            if not entries:
                raise ValueError("PyxisEnv requires at least one page")

        resolved_pages = []
        sample_references = []
        for entry in entries:
            if hasattr(entry, "image"):
                resolved_pages.append(entry.image)
                sample_references.append(getattr(entry, "reference", None))
            else:
                resolved_pages.append(entry)
                sample_references.append(None)
        self.pages = tuple(
            np.array(page, dtype=np.uint8, copy=True) for page in resolved_pages
        )
        self.reward_mode = resolved_reward_mode.value
        if resolved_reward_mode is RewardMode.UNPAIRED:
            if references is not None:
                raise ValueError(
                    "unpaired reward mode does not accept clean reference pages"
                )
            if any(hasattr(entry, "reference") for entry in entries):
                raise ValueError(
                    "unpaired reward mode does not accept data entries that carry a "
                    "clean reference page; use reference-free unpaired samples"
                )
            self.references = None
        else:
            if references is not None:
                if any(reference is not None for reference in sample_references):
                    raise ValueError(
                        "provide references either via samples or via references, not both"
                    )
                resolved_references = tuple(references)
            else:
                if any(reference is None for reference in sample_references):
                    raise ValueError(
                        "paired reward mode requires clean reference pages"
                    )
                resolved_references = tuple(sample_references)
            self.references = tuple(
                np.array(reference, dtype=np.uint8, copy=True)
                for reference in resolved_references
            )
            if len(self.references) != len(self.pages):
                raise ValueError("references must align with pages")
        self.max_steps = int(max_steps)
        self.step_cost = float(step_cost)
        renderer = renderer if renderer is not None else Cv2PageRenderer(preview_size=preview_size)
        if hasattr(renderer, "preview_size") and int(renderer.preview_size) != int(preview_size):
            raise ValueError(
                "preview_size must match the injected renderer.preview_size so "
                "observation_space stays consistent"
            )
        target = RestorationTarget()
        photometric_estimator = PhotometricDegradationEstimator()
        default_tools = {
            RestorationAction.FLAT: FlatRectifier(renderer, target),
            RestorationAction.CURVED: CurvedUnroller(renderer, target),
            RestorationAction.CREASE: CreaseRectifier(renderer, target),
            RestorationAction.PHOTO: PhotometricRestorationActionHandler(
                renderer, photometric_estimator, target
            ),
        }
        if tools is not None:
            default_tools.update(tools)
        if resolved_reward_mode is RewardMode.UNPAIRED:
            reward = UnpairedTerminalReward(
                UnpairedDegradationEstimator(target), step_cost=self.step_cost
            )
        else:
            reward = PairedTerminalReward(
                PairedPageErrorMetric(), step_cost=self.step_cost
            )
        self.session = RestorationSession(
            renderer=renderer,
            reward=reward,
            tools=default_tools,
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

    @classmethod
    def from_prepared(
        cls,
        *,
        manifest,
        output_dir,
        split: str = "train",
        mode: str = SessionMode.TRAIN.value,
        max_steps: int = 5,
        preview_size: int = 64,
        reward_mode: str = RewardMode.UNPAIRED.value,
        step_cost: float = 0.0,
    ) -> "PyxisEnv":
        """Build an env from a `pyxis prepare` output split."""
        samples = PreparedSampleLoader().load(manifest, output_dir, split)
        return cls(
            samples=samples,
            mode=mode,
            max_steps=max_steps,
            preview_size=preview_size,
            reward_mode=reward_mode,
            step_cost=step_cost,
        )

    def reset(self, *, seed=None, options=None, page_index: int | None = None):
        if seed is not None:
            if not isinstance(seed, (int, np.integer)) or int(seed) < 0:
                raise ValueError("seed must be a non-negative integer")
        resolved_options = dict(options or {})
        if page_index is None:
            page_index = int(resolved_options.pop("page_index", 0))
        else:
            page_index = int(page_index)
        if resolved_options:
            raise ValueError(f"unsupported reset options: {sorted(resolved_options)}")
        if not 0 <= page_index < len(self.pages):
            raise IndexError(f"page_index {page_index} is out of range")
        reference = (
            self.references[page_index] if self.references is not None else None
        )
        state = self.session.reset(self.pages[page_index], reference=reference)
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
        if self.samples is not None:
            sample = self.samples[page_index]
            info.update(
                {
                    "sample_id": sample.id,
                    "sample_kind": sample.kind.value,
                    "sample_group": sample.group,
                    "sample_split": sample.split.value,
                    "sample_frozen": sample.frozen,
                }
            )
        return self._observation(state), info

    def action_reports(self) -> dict:
        """Public tool reports for every action on the current state.

        Probing does not change the environment state or expose reference
        pages. Greedy evaluation uses this to choose the largest reported gain.
        """
        if self.state is None:
            raise RuntimeError("call reset() before action_reports()")
        return self.session.action_reports(self.state)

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
            "reward_mode": self.reward_mode,
            "reward_components": (
                outcome.reward_breakdown.as_dict()
                if outcome.reward_breakdown is not None
                else None
            ),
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
