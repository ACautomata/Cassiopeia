"""Training configuration for the CleanRL-style Pyxis PPO loop and baselines."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

from pyxis.core.data import Split
from pyxis.core.policy import BASELINE_POLICY_TYPES
from pyxis.core.reward import RewardMode

TRAIN_POLICY_TYPES = ("ppo", *BASELINE_POLICY_TYPES)
REWARD_MODES = tuple(mode.value for mode in RewardMode)

DEFAULT_TRAIN_SETTINGS = {
    "reward_mode": "paired",
    "split": "train",
    "policy_type": "ppo",
    "seed": 0,
    "max_steps": 5,
    "preview_size": 64,
    "step_cost": 0.0,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "learning_rate": 2.5e-4,
    "clip_coef": 0.2,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "update_epochs": 4,
    "num_minibatches": 1,
    "pages_per_iteration": 1,
    "validation_interval": 1,
    "iterations": 1,
    "hidden_dim": 64,
    "smoke": False,
}

# Fields that must match when resuming from a checkpoint.
RESUME_COMPAT_FIELDS = (
    "reward_mode",
    "split",
    "policy_type",
    "seed",
    "max_steps",
    "preview_size",
    "step_cost",
    "gamma",
    "gae_lambda",
    "learning_rate",
    "clip_coef",
    "ent_coef",
    "vf_coef",
    "max_grad_norm",
    "update_epochs",
    "num_minibatches",
    "pages_per_iteration",
    "validation_interval",
    "hidden_dim",
)


@dataclass(frozen=True)
class TrainConfig:
    manifest: str = ""
    prepared: str = ""
    output: str = ""
    reward_mode: str = "paired"
    split: str = "train"
    policy_type: str = "ppo"
    seed: int = 0
    max_steps: int = 5
    preview_size: int = 64
    step_cost: float = 0.0
    gamma: float = 0.99
    gae_lambda: float = 0.95
    learning_rate: float = 2.5e-4
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    num_minibatches: int = 1
    pages_per_iteration: int = 1
    validation_interval: int = 1
    iterations: int = 1
    hidden_dim: int = 64
    smoke: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TrainConfig":
        names = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in names})

    def validate(self) -> None:
        if not self.manifest or not self.prepared or not self.output:
            raise ValueError(
                "train requires --manifest, --prepared and --output "
                "(or a checkpoint that records them)"
            )
        if self.reward_mode not in REWARD_MODES:
            raise ValueError(
                f"unknown reward_mode {self.reward_mode!r}; expected one of {REWARD_MODES}"
            )
        if self.split not in {split.value for split in Split}:
            raise ValueError(f"unknown split {self.split!r}")
        if self.policy_type not in TRAIN_POLICY_TYPES:
            raise ValueError(
                f"unknown policy_type {self.policy_type!r}; expected one of "
                f"{TRAIN_POLICY_TYPES}"
            )
        for name in (
            "max_steps",
            "preview_size",
            "update_epochs",
            "num_minibatches",
            "pages_per_iteration",
            "validation_interval",
            "iterations",
            "hidden_dim",
        ):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1")
        if float(self.step_cost) < 0.0:
            raise ValueError("step_cost must be non-negative")
        if not 0.0 <= float(self.gamma) <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 <= float(self.gae_lambda) <= 1.0:
            raise ValueError("gae_lambda must be in [0, 1]")
        if float(self.learning_rate) <= 0.0:
            raise ValueError("learning_rate must be positive")
        if float(self.clip_coef) < 0.0:
            raise ValueError("clip_coef must be non-negative")
