"""Renderer interface owned by the inner core; implemented by outer adapters."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from pyxis.core.plan import RestorationPlan


class PageRenderer(Protocol):
    def render(self, original: np.ndarray, plan: RestorationPlan) -> np.ndarray:
        """Render the full-resolution page from the original page and plan."""
        ...

    def preview(self, page: np.ndarray) -> np.ndarray:
        """Render the fixed-size normalized policy preview of a page."""
        ...
