"""Restoration action vocabulary and status reports."""

from __future__ import annotations

from enum import IntEnum, StrEnum


class RestorationAction(IntEnum):
    """The fixed five-action restoration space (no continuous parameters)."""

    NOP = 0
    FLAT = 1
    CURVED = 2
    CREASE = 3
    PHOTO = 4

    @property
    def label(self) -> str:
        return _ACTION_LABELS[self]

    @classmethod
    def from_value(cls, value) -> "RestorationAction":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            for action in cls:
                if action.label == value:
                    return action
            raise ValueError(f"unknown restoration action {value!r}")
        return cls(int(value))


_ACTION_LABELS = {
    RestorationAction.NOP: "nop",
    RestorationAction.FLAT: "flat",
    RestorationAction.CURVED: "curved",
    RestorationAction.CREASE: "crease",
    RestorationAction.PHOTO: "photo",
}

ACTION_LABELS = tuple(_ACTION_LABELS[action] for action in RestorationAction)
NUM_ACTIONS = len(ACTION_LABELS)


class ActionStatus(StrEnum):
    """Outcome of applying one restoration action to a page state."""

    IMPROVED = "improved"
    CONVERGED = "converged"
    NOT_APPLICABLE = "not_applicable"
    NO_OP = "no_op"
