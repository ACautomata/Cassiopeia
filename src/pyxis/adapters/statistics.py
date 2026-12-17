"""Outer statistics services shared by evaluation and consistency reports."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import kendalltau, spearmanr


class RankCorrelation:
    """Rank-correlation service for paired/unpaired metric agreement."""

    def spearman(self, xs: list[float], ys: list[float]) -> float | None:
        if len(xs) < 2:
            return None
        if len(set(xs)) < 2 or len(set(ys)) < 2:
            return None
        try:
            value = float(spearmanr(xs, ys).statistic)
        except Exception:
            return None
        return value if math.isfinite(value) else None

    def kendall(self, xs: list[float], ys: list[float]) -> float | None:
        if len(xs) < 2:
            return None
        if len(set(xs)) < 2 or len(set(ys)) < 2:
            return None
        try:
            value = float(kendalltau(xs, ys).statistic)
        except Exception:
            return None
        return value if math.isfinite(value) else None


class SummaryStatistics:
    """Basic descriptive statistics for report metrics."""

    def describe(self, values: list[float]) -> dict:
        if not values:
            return {"mean": None, "min": None, "max": None, "std": None}
        arr = np.asarray(values, dtype=float)
        return {
            "mean": float(arr.mean()),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "std": float(arr.std()),
        }
