"""Checkpoint policy loading entry point for evaluation and consistency runs.

The registry lives in ``pyxis.adapters.checkpoint_registry``; importing this
module also registers the visual PPO checkpoint format from
``pyxis.policies.checkpoint``.
"""

from pyxis.adapters.checkpoint_registry import (
    CHECKPOINT_FORMAT_V1,
    CHECKPOINT_REGISTRY,
    CheckpointError,
    LoadedPolicy,
)
import pyxis.policies.checkpoint  # noqa: F401  (registers the visual PPO format)


class CheckpointPolicyLoader:
    """Load a policy from a checkpoint using the registered format loader."""

    def load(self, path) -> LoadedPolicy:
        return CHECKPOINT_REGISTRY.load(path)


__all__ = [
    "CHECKPOINT_FORMAT_V1",
    "CHECKPOINT_REGISTRY",
    "CheckpointError",
    "CheckpointPolicyLoader",
    "LoadedPolicy",
]
