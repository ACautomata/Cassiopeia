"""Checkpoint save/load for Pyxis policies (shared by train and evaluate).

The on-disk format is a JSON envelope with a top-level ``format`` field so the
evaluation checkpoint registry can load trained visual policies through the
same interface as baseline policy checkpoints. The model weights, optimizer
state and training metadata are stored as a base64-encoded ``torch.save``
payload inside it.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from pyxis.adapters.checkpoint_registry import CHECKPOINT_REGISTRY
from pyxis.adapters.storage import AtomicFileWriter
from pyxis.policies.visual import VisualActorCritic

CHECKPOINT_FORMAT = "pyxis-visual-ppo-v1"
CHECKPOINT_FORMAT_VERSION = 1


@dataclass(frozen=True)
class LoadedCheckpoint:
    """A reloaded policy plus its optimizer state and training metadata."""

    policy: VisualActorCritic
    policy_config: dict
    metadata: dict
    optimizer_state: dict | None


class PolicyCheckpointStore:
    """Save and reload visual PPO policy checkpoints."""

    def __init__(self):
        self.writer = AtomicFileWriter()

    def save(self, path, *, policy, optimizer=None, metadata=None) -> Path:
        path = Path(path)
        payload = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "policy_config": policy.architecture(),
            "policy_state_dict": policy.state_dict(),
            "optimizer_state_dict": (
                optimizer.state_dict() if optimizer is not None else None
            ),
            "metadata": dict(metadata or {}),
        }
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        envelope = {
            "format": CHECKPOINT_FORMAT,
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "policy_config": policy.architecture(),
            "payload_b64": base64.b64encode(buffer.getvalue()).decode("ascii"),
        }
        text = json.dumps(envelope, indent=2, sort_keys=True) + "\n"
        self.writer.write_text(path, text)
        return path

    def _load_payload(self, path, *, map_location="cpu") -> dict:
        try:
            envelope = json.loads(Path(path).read_text(encoding="utf-8"))
        except OSError as exc:
            raise ValueError(f"cannot read checkpoint {path}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"checkpoint {path} is not valid JSON: {exc}") from exc
        if not isinstance(envelope, dict) or envelope.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint")
        try:
            raw = base64.b64decode(envelope["payload_b64"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"checkpoint {path} has an invalid payload: {exc}") from exc
        payload = torch.load(
            io.BytesIO(raw), map_location=map_location, weights_only=True
        )
        if not isinstance(payload, dict) or "policy_state_dict" not in payload:
            raise ValueError(f"{path} is not a Pyxis policy checkpoint")
        return payload

    def load(self, path, *, map_location="cpu") -> LoadedCheckpoint:
        """Load a policy checkpoint written by ``save``."""
        payload = self._load_payload(path, map_location=map_location)
        policy_config = dict(payload.get("policy_config") or {})
        policy = VisualActorCritic(**policy_config)
        policy.load_state_dict(payload["policy_state_dict"])
        policy.eval()
        policy.checkpoint_metadata = dict(payload.get("metadata") or {})
        return LoadedCheckpoint(
            policy=policy,
            policy_config=policy_config,
            metadata=dict(payload.get("metadata") or {}),
            optimizer_state=payload.get("optimizer_state_dict"),
        )

    def load_policy(self, path, *, map_location="cpu") -> VisualActorCritic:
        """Convenience loader for evaluation: returns the policy in eval mode."""
        return self.load(path, map_location=map_location).policy


class VisualCheckpointLoader:
    """Registry loader for ``pyxis-visual-ppo-v1`` checkpoints."""

    def __init__(self):
        self.store = PolicyCheckpointStore()

    def __call__(self, payload: dict, path: Path) -> VisualActorCritic:
        return self.store.load(path).policy


CHECKPOINT_REGISTRY.register(CHECKPOINT_FORMAT, VisualCheckpointLoader())
