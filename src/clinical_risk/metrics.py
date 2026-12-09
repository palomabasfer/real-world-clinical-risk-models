"""Metrics with patient weights, so that bootstrap resamples of patients are cheap."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def auc(y, p, w=None) -> float:
    return float(roc_auc_score(y, p, sample_weight=w))


def pr_auc(y, p, w=None) -> float:
    return float(average_precision_score(y, p, sample_weight=w))


def brier(y, p, w=None) -> float:
    return float(np.average((p - y) ** 2, weights=w))


def log_loss(y, p, w=None) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.average(y * np.log(p) + (1 - y) * np.log(1 - p), weights=w))


def calibration_bins(y, p, bins: int = 10) -> dict:
    """Equal-count reliability bins, expected calibration error and the calibration slope."""
    order = np.argsort(p)
    rows = [
        {"predicted": float(p[g].mean()), "observed": float(y[g].mean()), "n": int(len(g))}
        for g in np.array_split(order, bins)
    ]
    ece = sum(r["n"] * abs(r["predicted"] - r["observed"]) for r in rows) / len(p)
    return {"bins": rows, "ece": float(ece)}


def calibration_slope(y, p) -> float:
    """Slope of a logistic recalibration on the log-odds: 1 is ideal, <1 means over-confident."""
    from sklearn.linear_model import LogisticRegression

    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))[:, None]
    return float(LogisticRegression(C=1e6, max_iter=500).fit(z, y).coef_[0, 0])


def net_benefit(y, p, threshold: float, w=None) -> float:
    """Decision-curve net benefit: true positives minus false positives weighted by the odds."""
    w = np.ones(len(y)) if w is None else w
    flag = p >= threshold
    n = w.sum()
    tp = (w * flag * y).sum() / n
    fp = (w * flag * (1 - y)).sum() / n
    return float(tp - fp * threshold / (1 - threshold))


def treat_all_net_benefit(y, threshold: float, w=None) -> float:
    w = np.ones(len(y)) if w is None else w
    prevalence = (w * y).sum() / w.sum()
    return float(prevalence - (1 - prevalence) * threshold / (1 - threshold))


def flag_top(p, share: float) -> np.ndarray:
    """Flag the highest-risk `share` of patients (ties broken by position, deterministic)."""
    n = max(1, int(round(share * len(p))))
    flagged = np.zeros(len(p), bool)
    flagged[np.argsort(-p, kind="stable")[:n]] = True
    return flagged


def top_share_metrics(y, flagged, w=None) -> dict:
    w = np.ones(len(y)) if w is None else w
    caught = (w * flagged * y).sum()
    prevalence = (w * y).sum() / w.sum()
    ppv = caught / max((w * flagged).sum(), 1e-12)
    return {
        "sensitivity": float(caught / (w * y).sum()),
        "ppv": float(ppv),
        "lift": float(ppv / prevalence),
    }
