"""Small visual actor-critic network for the Pyxis discrete action space."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from pyxis.core.actions import NUM_ACTIONS


class ObservationTensors:
    """Convert a single or batched observation dict into model input tensors."""

    @staticmethod
    def to_tensor(value) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value
        return torch.as_tensor(np.asarray(value))

    @classmethod
    def from_observation(
        cls, observation: Mapping[str, np.ndarray]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        preview = cls.to_tensor(observation["preview"]).float()
        if preview.ndim == 3:
            preview = preview.unsqueeze(0)
        preview = preview.permute(0, 3, 1, 2)

        history = cls.to_tensor(observation["action_history"]).float()
        if history.ndim == 2:
            history = history.unsqueeze(0)
        history = history.reshape(history.shape[0], -1)

        remaining = cls.to_tensor(observation["remaining_steps"]).float()
        if remaining.ndim == 1:
            remaining = remaining.unsqueeze(0)
        remaining = remaining.reshape(remaining.shape[0], -1)
        return preview, history, remaining


class VisualActorCritic(nn.Module):
    """CNN preview encoder + action-history/remaining-steps encoder -> actor/critic.

    The architecture is fully described by ``architecture()`` so a checkpoint
    can be reloaded by evaluation without importing training code. It also
    implements the evaluation ``Policy`` protocol (``act(observation, info)``).
    """

    name = "visual_actor_critic"
    needs_action_reports = False

    def __init__(
        self,
        *,
        preview_size: int = 64,
        max_steps: int = 5,
        hidden_dim: int = 64,
        num_actions: int = NUM_ACTIONS,
    ):
        super().__init__()
        self.preview_size = int(preview_size)
        self.max_steps = int(max_steps)
        self.hidden_dim = int(hidden_dim)
        self.num_actions = int(num_actions)

        self.visual = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        visual_dim = 32 * 4 * 4
        self.history = nn.Sequential(
            nn.Linear(self.max_steps * self.num_actions, 32),
            nn.ReLU(),
        )
        self.remaining = nn.Sequential(nn.Linear(1, 16), nn.ReLU())
        self.trunk = nn.Sequential(
            nn.Linear(visual_dim + 32 + 16, self.hidden_dim),
            nn.ReLU(),
        )
        self.actor = nn.Linear(self.hidden_dim, self.num_actions)
        self.critic = nn.Linear(self.hidden_dim, 1)

    def architecture(self) -> dict:
        return {
            "preview_size": self.preview_size,
            "max_steps": self.max_steps,
            "hidden_dim": self.hidden_dim,
            "num_actions": self.num_actions,
        }

    def forward(self, observation: Mapping[str, np.ndarray]):
        preview, history, remaining = ObservationTensors.from_observation(observation)
        features = self.trunk(
            torch.cat(
                [self.visual(preview), self.history(history), self.remaining(remaining)],
                dim=-1,
            )
        )
        logits = self.actor(features)
        value = self.critic(features).squeeze(-1)
        return logits, value

    def distribution_and_value(self, observation: Mapping[str, np.ndarray]):
        logits, value = self(observation)
        return Categorical(logits=logits), value

    @torch.no_grad()
    def select_action(
        self,
        observation: Mapping[str, np.ndarray],
        *,
        deterministic: bool = False,
    ) -> int:
        logits, _ = self(observation)
        if deterministic:
            return int(torch.argmax(logits, dim=-1).item())
        return int(Categorical(logits=logits).sample().item())

    def act(self, observation, info=None) -> int:
        """Evaluation policy-protocol entry point (deterministic inference)."""
        return self.select_action(observation, deterministic=True)
