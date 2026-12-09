"""Uncertainty over queries: bootstrap intervals, paired tests and FDR correction."""

from __future__ import annotations

import numpy as np


def resamples(n: int, draws: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(draws, n))


def bootstrap_mean(
    values: np.ndarray, draws: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of a per-query metric with a 95% percentile interval (queries are resampled)."""
    values = np.asarray(values, dtype=float)
    means = values[resamples(len(values), draws, seed)].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, draws: int = 2000, seed: int = 0
) -> tuple[float, float, float, float]:
    """Mean difference a - b over the same queries: (difference, low, high, two-sided p)."""
    difference = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    means = difference[resamples(len(difference), draws, seed)].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(difference.mean()), float(low), float(high), float(min(1.0, max(p, 1 / draws)))


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """False-discovery-rate adjusted p-values, in the original order."""
    order = np.argsort(p_values)
    ranked = np.asarray(p_values)[order] * len(p_values) / np.arange(1, len(p_values) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty(len(p_values))
    result[order] = np.minimum(adjusted, 1.0)
    return result.tolist()


def interval_of(draws) -> dict:
    """Mean and 95% percentile interval of bootstrap draws."""
    draws = np.asarray(draws, dtype=float)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"mean": float(draws.mean()), "low": float(low), "high": float(high)}


def patient_weights(codes: np.ndarray, draws: int, seed: int):
    """Bootstrap by patient: yield one weight per row (how often its patient was drawn)."""
    rng = np.random.default_rng(seed)
    groups = int(codes.max()) + 1
    for _ in range(draws):
        yield np.bincount(rng.integers(0, groups, groups), minlength=groups)[codes].astype(float)


def two_sided_p(draws) -> float:
    draws = np.asarray(draws, dtype=float)
    p = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    return float(min(1.0, max(p, 1 / len(draws))))
