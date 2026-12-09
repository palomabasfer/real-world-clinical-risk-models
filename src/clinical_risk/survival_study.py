"""Experiment 2: time to death in advanced lung cancer with Cox proportional-hazards models.
Everything except the Cox fit itself (statsmodels) is written here: the concordance index, the
Kaplan-Meier estimate and the log-rank test."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.duration.hazard_regression import PHReg

from .config import Config
from .data.survival import COVARIATES, LABELS, Survival
from .statistics import benjamini_hochberg, interval_of, two_sided_p

log = logging.getLogger(__name__)

MODELS = {
    "ecog": ["ph_ecog"],
    "age_sex": ["age", "sex"],
    "karnofsky_ecog": ["ph_ecog", "ph_karno", "pat_karno"],
    "full": COVARIATES,
}
PAIRS = [
    ("full", "ecog"),
    ("full", "age_sex"),
    ("karnofsky_ecog", "ecog"),
    ("full", "karnofsky_ecog"),
]


# ----------------------------------------------------------------------------- metrics
def comparable_pairs(time, event) -> np.ndarray:
    """Pairs (i, j) where patient i died before patient j was last seen."""
    time, event = np.asarray(time), np.asarray(event)
    return (time[:, None] < time[None, :]) & (event[:, None] == 1)


def concordance_matrix(risk) -> np.ndarray:
    """1 where i has the higher risk, 0.5 on ties, 0 otherwise (for every ordered pair)."""
    risk = np.asarray(risk, float)
    return (risk[:, None] > risk[None, :]) + 0.5 * (risk[:, None] == risk[None, :])


def concordance_index(time, event, risk, weights=None) -> float:
    """Harrell's C: among comparable pairs, how often the earlier death had the higher risk."""
    comp = comparable_pairs(time, event)
    pair_w = comp if weights is None else comp * np.outer(weights, weights)
    return float((pair_w * concordance_matrix(risk)).sum() / pair_w.sum())


def kaplan_meier(time, event, grid=None):
    """Product-limit estimate: (times, survival), plus S at the requested grid."""
    time, event = np.asarray(time, float), np.asarray(event)
    times = np.unique(time[event == 1])
    surv, s = [], 1.0
    for t in times:
        at_risk = (time >= t).sum()
        deaths = ((time == t) & (event == 1)).sum()
        s *= 1 - deaths / at_risk
        surv.append(s)
    times, surv = np.asarray(times), np.asarray(surv)
    if grid is None:
        return times, surv
    idx = np.searchsorted(times, grid, side="right") - 1
    return np.where(idx >= 0, surv[np.maximum(idx, 0)], 1.0)


def logrank(time, event, group) -> tuple[float, float]:
    """Multi-group log-rank test: (chi-square, p)."""
    time, event, group = np.asarray(time, float), np.asarray(event), np.asarray(group)
    labels = np.unique(group)[:-1]
    observed_minus_expected = np.zeros(len(labels))
    variance = np.zeros((len(labels), len(labels)))
    for t in np.unique(time[event == 1]):
        at_risk = time >= t
        n = at_risk.sum()
        d = ((time == t) & (event == 1)).sum()
        n_k = np.array([(at_risk & (group == g)).sum() for g in labels])
        d_k = np.array([((time == t) & (event == 1) & (group == g)).sum() for g in labels])
        observed_minus_expected += d_k - d * n_k / n
        if n > 1:
            factor = d * (n - d) / (n - 1) / n
            variance += factor * (np.diag(n_k) - np.outer(n_k, n_k) / n)
    chi = float(observed_minus_expected @ np.linalg.pinv(variance) @ observed_minus_expected)
    return chi, float(stats.chi2.sf(chi, len(labels)))


# ------------------------------------------------------------------------------ Cox model
@dataclass
class Cox:
    columns: list
    median: pd.Series
    mean: pd.Series
    std: pd.Series
    params: np.ndarray
    times: np.ndarray
    cumhaz: np.ndarray
    result: object

    def design(self, X: pd.DataFrame) -> np.ndarray:
        Z = X[self.columns].fillna(self.median)
        return ((Z - self.mean) / self.std).to_numpy()

    def risk(self, X: pd.DataFrame) -> np.ndarray:
        return self.design(X) @ self.params

    def survival(self, X: pd.DataFrame, horizon: float) -> np.ndarray:
        i = np.searchsorted(self.times, horizon, side="right") - 1
        base = self.cumhaz[i] if i >= 0 else 0.0
        return np.exp(-base * np.exp(self.risk(X)))


def fit_cox(X: pd.DataFrame, time, event, columns) -> Cox:
    Z = X[columns]
    median = Z.median()
    Z = Z.fillna(median)
    mean, std = Z.mean(), Z.std().replace(0, 1.0)
    result = PHReg(time, ((Z - mean) / std).to_numpy(), status=event, ties="breslow").fit(
        disp=False
    )
    times, cumhaz = result.baseline_cumulative_hazard[0][:2]
    return Cox(
        list(columns),
        median,
        mean,
        std,
        np.asarray(result.params),
        np.asarray(times),
        np.asarray(cumhaz),
        result,
    )


def hazard_ratios(model: Cox) -> list[dict]:
    """Hazard ratio per natural unit with 95% interval, for the model fitted on all patients."""
    rows = []
    for name, beta, se, p, sd in zip(
        model.columns, model.params, model.result.bse, model.result.pvalues, model.std
    ):
        rows.append(
            {
                "feature": name,
                "label": LABELS.get(name, name),
                "hr": float(np.exp(beta / sd)),
                "low": float(np.exp((beta - 1.96 * se) / sd)),
                "high": float(np.exp((beta + 1.96 * se) / sd)),
                "p": float(p),
                "hr_per_sd": float(np.exp(beta)),
                "sd": float(sd),
            }
        )
    return rows


def proportional_hazards_check(model: Cox, time, event) -> list[dict]:
    """Correlation of each covariate's Schoenfeld residuals with event time (rank)."""
    residuals = np.asarray(model.result.schoenfeld_residuals)
    died = np.asarray(event) == 1
    ranks = stats.rankdata(np.asarray(time)[died])
    out = []
    for j, name in enumerate(model.columns):
        rho, p = stats.spearmanr(ranks, residuals[died, j])
        out.append({"feature": name, "rho": float(rho), "p": float(p)})
    return out


# --------------------------------------------------------------------------- experiment
def zscore(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() or 1.0)


def run_survival(config: Config, data: Survival, small: bool = False) -> dict:
    X, time, event, n = data.X, data.time, data.event, len(data.X)
    horizon = float(config.horizon_days)
    repeats = 2 if small else config.survival_repeats
    risk = {m: np.zeros((repeats, n)) for m in MODELS}
    surv = {m: np.zeros((repeats, n)) for m in MODELS}
    for r in range(repeats):
        order = np.random.default_rng(config.seed + r).permutation(n)
        for fold in np.array_split(order, config.survival_folds):
            train = np.setdiff1d(np.arange(n), fold)
            for name, columns in MODELS.items():
                cox = fit_cox(X.iloc[train], time[train], event[train], columns)
                risk[name][r, fold] = cox.risk(X.iloc[fold])
                surv[name][r, fold] = cox.survival(X.iloc[fold], horizon)
    per_repeat = {
        m: [concordance_index(time, event, risk[m][r]) for r in range(repeats)] for m in MODELS
    }
    mean_risk = {
        m: zscore(np.mean([zscore(risk[m][r]) for r in range(repeats)], axis=0)) for m in MODELS
    }

    comp = comparable_pairs(time, event)
    conc = {m: concordance_matrix(mean_risk[m]) for m in MODELS}
    rng = np.random.default_rng(config.seed)
    draws = {m: [] for m in MODELS}
    for _ in range(config.survival_bootstrap):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        pair_w = comp * np.outer(w, w)
        total = pair_w.sum()
        for m in MODELS:
            draws[m].append((pair_w * conc[m]).sum() / total)
    summary = {
        m: {
            "c_index": interval_of(draws[m]),
            "c_index_point": concordance_index(time, event, mean_risk[m]),
            "c_index_repeats": interval_of(per_repeat[m]),
            "c_index_repeat_sd": float(np.std(per_repeat[m])),
            "covariates": MODELS[m],
        }
        for m in MODELS
    }
    paired = []
    for a, b in PAIRS:
        diff = np.array(draws[a]) - np.array(draws[b])
        paired.append({"a": a, "b": b, **interval_of(diff), "p": two_sided_p(diff)})
    for row, adj in zip(paired, benjamini_hochberg([r["p"] for r in paired])):
        row["p_adjusted"] = adj

    # Risk groups from out-of-fold scores of the full model.
    score = mean_risk["full"]
    cuts = np.quantile(score, [1 / 3, 2 / 3])
    group = np.digitize(score, cuts)
    names = ["low", "medium", "high"]
    grid = np.linspace(0, float(time.max()), 80)
    km = {}
    for g, name in enumerate(names):
        mask = group == g
        t, s = kaplan_meier(time[mask], event[mask])
        below = np.flatnonzero(s <= 0.5)
        km[name] = {
            "n": int(mask.sum()),
            "events": int(event[mask].sum()),
            "curve": [float(v) for v in kaplan_meier(time[mask], event[mask], grid)],
            "median_days": float(t[below[0]]) if len(below) else None,
            "survival_at_horizon": float(
                kaplan_meier(time[mask], event[mask], np.array([horizon]))[0]
            ),
        }
    chi, p = logrank(time, event, group)

    predicted = np.mean(surv["full"], axis=0)
    bins = np.array_split(np.argsort(predicted), 5)
    calibration = [
        {
            "predicted": float(predicted[b].mean()),
            "observed": float(kaplan_meier(time[b], event[b], np.array([horizon]))[0]),
            "n": int(len(b)),
        }
        for b in bins
    ]

    full = fit_cox(X, time, event, COVARIATES)
    return {
        "n_patients": int(n),
        "events": int(event.sum()),
        "horizon_days": int(horizon),
        "median_follow_up_days": float(np.median(time)),
        "repeats": repeats,
        "summary": summary,
        "paired": paired,
        "risk_groups": {
            "grid": [float(g) for g in grid],
            "groups": km,
            "logrank": {"chi2": chi, "p": p},
        },
        "calibration_at_horizon": calibration,
        "hazard_ratios": hazard_ratios(full),
        "proportional_hazards": proportional_hazards_check(full, time, event),
        "issues": data.issues,
    }
