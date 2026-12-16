"""Checkpoint policy loading with a registrable format dispatcher.

Checkpoints are JSON documents with a top-level ``format`` string. Each format
is handled by a registered loader ``(payload, path) -> Policy``. The built-in
``pyxis-policy-v1`` format stores a baseline policy specification and exists so
``pyxis evaluate`` can exercise the checkpoint path before the PPO trainer
lands. Later tickets (for example the CleanRL-style PPO trainer) register their
own format with :func:`register_checkpoint_loader` without changing the
evaluator or the policy interface.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from pyxis.core.data import DataError
from pyxis.core.policy import (
    FixedOrderPolicy,
    GreedyPolicy,
    Policy,
    UniformRandomPolicy,
)

CHECKPOINT_FORMAT_V1 = "pyxis-policy-v1"


class CheckpointError(DataError):
    """Raised when a checkpoint is missing, malformed or uses an unknown format."""


CheckpointLoader = Callable[[dict, Path], Policy]


@dataclass(frozen=True)
class LoadedPolicy:
    policy: Policy
    format: str
    path: Path


_LOADERS: dict[str, CheckpointLoader] = {}


def register_checkpoint_loader(format_name: str, loader: CheckpointLoader) -> None:
    """Register a checkpoint loader for a top-level checkpoint ``format``."""
    if not isinstance(format_name, str) or not format_name.strip():
        raise ValueError("checkpoint format name must be a non-empty string")
    if not callable(loader):
        raise TypeError("checkpoint loader must be callable")
    _LOADERS[format_name] = loader


def registered_checkpoint_formats() -> tuple[str, ...]:
    return tuple(sorted(_LOADERS))


def _load_policy_v1(payload: dict, path: Path) -> Policy:
    spec = payload.get("policy")
    if not isinstance(spec, dict):
        raise CheckpointError(
            f"checkpoint {path}: format {CHECKPOINT_FORMAT_V1!r} requires a 'policy' object"
        )
    policy_type = spec.get("type")
    if policy_type == "fixed_order":
        actions = spec.get("actions")
        if actions is None:
            return FixedOrderPolicy()
        if not isinstance(actions, list):
            raise CheckpointError(
                f"checkpoint {path}: fixed_order 'actions' must be a list"
            )
        try:
            return FixedOrderPolicy(actions)
        except ValueError as exc:
            raise CheckpointError(f"checkpoint {path}: {exc}") from exc
    if policy_type == "random":
        try:
            return UniformRandomPolicy(seed=int(spec.get("seed", 0)))
        except (TypeError, ValueError) as exc:
            raise CheckpointError(
                f"checkpoint {path}: invalid random policy seed: {exc}"
            ) from exc
    if policy_type == "greedy":
        return GreedyPolicy()
    raise CheckpointError(
        f"checkpoint {path}: unknown policy type {policy_type!r} in "
        f"{CHECKPOINT_FORMAT_V1!r} checkpoint"
    )


register_checkpoint_loader(CHECKPOINT_FORMAT_V1, _load_policy_v1)


def load_checkpoint_policy(path) -> LoadedPolicy:
    """Load a policy from a checkpoint using its registered format loader."""
    checkpoint_path = Path(path)
    try:
        payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CheckpointError(f"cannot read checkpoint {checkpoint_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise CheckpointError(
            f"checkpoint {checkpoint_path} is not valid JSON: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise CheckpointError(
            f"checkpoint {checkpoint_path}: expected a JSON object"
        )
    format_name = payload.get("format")
    if not isinstance(format_name, str) or not format_name.strip():
        raise CheckpointError(
            f"checkpoint {checkpoint_path}: missing required 'format' field"
        )
    if format_name not in _LOADERS:
        # Let optional policy packages register their own checkpoint formats.
        try:
            import pyxis.policies.checkpoint  # noqa: F401
        except ImportError:
            pass
    loader = _LOADERS.get(format_name)
    if loader is None:
        formats = ", ".join(registered_checkpoint_formats()) or "(none)"
        raise CheckpointError(
            f"checkpoint {checkpoint_path}: unknown format {format_name!r}; "
            f"registered formats: {formats}"
        )
    policy = loader(payload, checkpoint_path)
    if not hasattr(policy, "act") or not callable(policy.act):
        raise CheckpointError(
            f"checkpoint {checkpoint_path}: loader for {format_name!r} did not "
            "return a policy implementing act()"
        )
    return LoadedPolicy(policy=policy, format=format_name, path=checkpoint_path)
