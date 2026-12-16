"""Checkpoint save/load for Pyxis policies (shared by train and evaluate).

The on-disk format is a JSON envelope with a top-level ``format`` field so the
evaluation checkpoint dispatcher (``pyxis.adapters.checkpoints``) can load
trained visual policies through the same registered-loader interface as
baseline policy checkpoints. The model weights, optimizer state and training
metadata are stored as a base64-encoded ``torch.save`` payload inside it.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from pyxis.adapters.checkpoints import register_checkpoint_loader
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
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    envelope = {
        "format": CHECKPOINT_FORMAT,
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "policy_config": policy.architecture(),
        "payload_b64": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }
    text = json.dumps(envelope, indent=2, sort_keys=True) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path


def _load_payload(path, *, map_location="cpu") -> dict:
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
        io.BytesIO(raw), map_location=map_location, weights_only=False
    )
    if not isinstance(payload, dict) or "policy_state_dict" not in payload:
        raise ValueError(f"{path} is not a Pyxis policy checkpoint")
    return payload


def load_checkpoint(path, *, map_location="cpu") -> LoadedCheckpoint:
    """Load a policy checkpoint written by `save_checkpoint`.

    Evaluation code only needs ``load_policy(path)`` or
    ``load_checkpoint(path).policy`` and ``policy.select_action(obs,
    deterministic=True)`` (``policy.act(obs, info)`` is also supported).
    """
    payload = _load_payload(path, map_location=map_location)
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


def _load_policy_from_envelope(payload: dict, path: Path) -> VisualActorCritic:
    return load_checkpoint(path).policy


register_checkpoint_loader(CHECKPOINT_FORMAT, _load_policy_from_envelope)
