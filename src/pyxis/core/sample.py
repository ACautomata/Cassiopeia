"""Page data entries: paired samples carry a reference, unpaired ones cannot."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np


def _readonly_copy(image: np.ndarray) -> np.ndarray:
    arr = np.array(image, dtype=np.uint8, copy=True)
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True, slots=True)
class UnpairedPageSample:
    """A page sample without a clean reference page.

    The type has no reference field, so unpaired data entries cannot expose a
    clean reference even if downstream code tries to read one.
    """

    page: np.ndarray
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "page", _readonly_copy(self.page))


@dataclass(frozen=True, slots=True)
class PairedPageSample:
    """A page sample paired with its hidden clean reference page."""

    page: np.ndarray
    reference: np.ndarray
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "page", _readonly_copy(self.page))
        object.__setattr__(self, "reference", _readonly_copy(self.reference))
