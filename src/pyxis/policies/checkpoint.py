"""Checkpoint save/load for Pyxis policies (shared by train and evaluate)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from pyxis.policies.visual import VisualActorCritic

CHECKPOINT_FORMAT_VERSION = 1


@dataclass(frozen=True)
class LoadedCheckpoint:
    """A reloaded policy plus its optimizer state and training metadata."""

    policy: VisualActorCritic
    policy_config: dict
    metadata: dict
    optimizer_state: dict | None


def save_checkpoint(path, *, policy, optimizer=None, metadata=None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "policy_config": policy.architecture(),
        "policy_state_dict": policy.state_dict(),
        "optimizer_state_dict": (
            optimizer.state_dict() if optimizer is not None else None
        ),
        "metadata": dict(metadata or {}),
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def load_checkpoint(path, *, map_location="cpu") -> LoadedCheckpoint:
    """Load a policy checkpoint written by `save_checkpoint`.

    Evaluation code only needs ``load_policy(path)`` or
    ``load_checkpoint(path).policy`` and ``policy.select_action(obs,
    deterministic=True)``.
    """
    payload = torch.load(
        Path(path), map_location=map_location, weights_only=False
    )
    if not isinstance(payload, dict) or "policy_state_dict" not in payload:
        raise ValueError(f"{path} is not a Pyxis policy checkpoint")
    policy_config = dict(payload.get("policy_config") or {})
    policy = VisualActorCritic(**policy_config)
    policy.load_state_dict(payload["policy_state_dict"])
    policy.eval()
    return LoadedCheckpoint(
        policy=policy,
        policy_config=policy_config,
        metadata=dict(payload.get("metadata") or {}),
        optimizer_state=payload.get("optimizer_state_dict"),
    )


def load_policy(path, *, map_location="cpu") -> VisualActorCritic:
    """Convenience loader for evaluation: returns the policy in eval mode."""
    return load_checkpoint(path, map_location=map_location).policy
