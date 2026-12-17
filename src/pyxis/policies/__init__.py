"""Policy interfaces and checkpoint helpers shared by training and evaluation."""

from pyxis.core.policy import Policy
from pyxis.policies.checkpoint import (
    LoadedCheckpoint,
    PolicyCheckpointStore,
)
from pyxis.policies.visual import VisualActorCritic

CHECKPOINT_STORE = PolicyCheckpointStore()
load_checkpoint = CHECKPOINT_STORE.load
load_policy = CHECKPOINT_STORE.load_policy
save_checkpoint = CHECKPOINT_STORE.save

__all__ = [
    "CHECKPOINT_STORE",
    "LoadedCheckpoint",
    "Policy",
    "PolicyCheckpointStore",
    "VisualActorCritic",
    "load_checkpoint",
    "load_policy",
    "save_checkpoint",
]
