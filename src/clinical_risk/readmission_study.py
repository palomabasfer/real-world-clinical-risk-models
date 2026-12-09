"""Experiment 1: 30-day readmission after a diabetes hospital stay, with calibration, clinical
utility, a patient-leakage check, explanations and a fairness audit."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict

from . import fairness, metrics, models
from .config import Config
from .data import Readmission
from .statistics import benjamini_hochberg, interval_of, patient_weights, two_sided_p

log = logging.getLogger(__name__)

PAIRS = [("lightgbm", "logistic"), ("lightgbm", "lace"), ("logistic", "lace")]


def split_by_patient(patient, test_size: float, seed: int):
    """Train/test row indices such that no patient appears on both sides."""
    unique = np.unique(patient)
    rng = np.random.default_rng(seed)
    test_patients = rng.choice(unique, size=int(round(test_size * len(unique))), replace=False)
    test = np.isin(patient, test_patients)
    return np.flatnonzero(~test), np.flatnonzero(test)


def leakage_check(config: Config, data: Readmission, params: dict, small: bool) -> dict:
    """The same model evaluated on a split by encounter and on a split by patient."""
    rows = {"by_encounter": [], "by_patient": [], "shared": []}
    for r in range(config.leakage_repeats):
        seed = config.seed + 100 + r
        train, test = split_by_patient(data.patient, config.test_size, seed)
        n_test = len(test)
        rng = np.random.default_rng(seed)
        test_random = rng.choice(len(data.y), size=n_test, replace=False)
        train_random = np.setdiff1d(np.arange(len(data.y)), test_random)
        for label, tr, te in (
            ("by_patient", train, test),
            ("by_encounter", train_random, test_random),
        ):
            model = models.build("lightgbm", config.seed, params).fit(data.X.iloc[tr], data.y[tr])
            rows[label].append(metrics.auc(data.y[te], model.predict_proba(data.X.iloc[te])[:, 1]))
        rows["shared"].append(
            float(np.isin(data.patient[test_random], data.patient[train_random]).mean())
        )
    return {
        "auc_by_patient": interval_of(rows["by_patient"]),
        "auc_by_encounter": interval_of(rows["by_encounter"]),
        "share_of_test_with_seen_patient": float(np.mean(rows["shared"])),
        "repeats": config.leakage_repeats,
    }


def run_readmission(config: Config, data: Readmission, small: bool = False) -> dict:
    train, test = split_by_patient(data.patient, config.test_size, config.seed)
    X_tr, X_te = data.X.iloc[train], data.X.iloc[test]
    y_tr, y_te = data.y[train], data.y[test]
    g_tr = data.patient[train]
    codes = pd.factorize(data.patient[test])[0]

    fitted, tuning = {}, {}
    for name in models.TUNED:
        log.info("tuning %s", name)
        search = models.tune(name, X_tr, y_tr, g_tr, config.cv_folds, config.seed, small)
        fitted[name] = search.best_estimator_
        tuning[name] = {
            "best_params": search.best_params_,
            "cv_log_loss": float(-search.best_score_),
            "grid_size": len(search.cv_results_["params"]),
        }
    log.info("calibrating lightgbm")
    base = models.build("lightgbm", config.seed, tuning["lightgbm"]["best_params"])
    fitted["lightgbm_cal"] = models.calibrated(base, X_tr, y_tr, g_tr, config.cv_folds)
    scores = {n: m.predict_proba(X_te)[:, 1] for n, m in fitted.items()}
    scores["lace"] = models.lace_like(X_te)

    log.info("cluster bootstrap over %d test patients", codes.max() + 1)
    draws = {n: {"auc": [], "pr_auc": [], "brier": []} for n in scores}
    for w in patient_weights(codes, config.n_bootstrap, config.seed):
        for n, s in scores.items():
            draws[n]["auc"].append(metrics.auc(y_te, s, w))
            draws[n]["pr_auc"].append(metrics.pr_auc(y_te, s, w))
            if n != "lace":
                draws[n]["brier"].append(metrics.brier(y_te, s, w))
    summary = {}
    for n, s in scores.items():
        entry = {"auc": interval_of(draws[n]["auc"]), "pr_auc": interval_of(draws[n]["pr_auc"])}
        if n != "lace":
            entry.update(
                brier=interval_of(draws[n]["brier"]),
                log_loss=metrics.log_loss(y_te, s),
                calibration=metrics.calibration_bins(y_te, s),
                slope=metrics.calibration_slope(y_te, s),
            )
        summary[n] = entry
    paired = []
    for a, b in PAIRS:
        diff = np.array(draws[a]["auc"]) - np.array(draws[b]["auc"])
        paired.append(
            {"metric": "auc", "a": a, "b": b, **interval_of(diff), "p": two_sided_p(diff)}
        )
    diff = np.array(draws["lightgbm_cal"]["brier"]) - np.array(draws["lightgbm"]["brier"])
    paired.append(
        {
            "metric": "brier",
            "a": "lightgbm_cal",
            "b": "lightgbm",
            **interval_of(diff),
            "p": two_sided_p(diff),
        }
    )
    for row, adj in zip(paired, benjamini_hochberg([r["p"] for r in paired])):
        row["p_adjusted"] = adj

    top = []
    for n in ("lightgbm_cal", "logistic", "lace"):
        for b in config.budgets:
            flagged = metrics.flag_top(scores[n], b)
            lifts = [
                metrics.top_share_metrics(y_te, flagged, w)
                for w in patient_weights(codes, min(config.n_bootstrap, 300), config.seed + 2)
            ]
            point = metrics.top_share_metrics(y_te, flagged)
            top.append(
                {
                    "model": n,
                    "budget": b,
                    **{
                        k: {
                            "value": point[k],
                            **{
                                kk: v
                                for kk, v in interval_of([d[k] for d in lifts]).items()
                                if kk != "mean"
                            },
                        }
                        for k in point
                    },
                }
            )
    curve = [
        {
            "threshold": t,
            **{n: metrics.net_benefit(y_te, scores[n], t) for n in ("lightgbm_cal", "logistic")},
            "treat_all": metrics.treat_all_net_benefit(y_te, t),
            "treat_none": 0.0,
        }
        for t in config.thresholds
    ]

    log.info("patient-leakage check")
    leak = leakage_check(config, data, tuning["lightgbm"]["best_params"], small)

    log.info("explanations")
    sample = np.random.default_rng(config.seed).choice(
        len(X_te), size=min(config.shap_sample, len(X_te)), replace=False
    )
    contrib = models.tree_contributions(fitted["lightgbm"], X_te.iloc[sample])
    importance = contrib.abs().mean().sort_values(ascending=False)

    log.info("fairness audit")
    p_flag = scores["lightgbm"]
    fair = fairness.audit(
        y_te,
        p_flag,
        data.audit.iloc[test].reset_index(drop=True),
        codes,
        config.fairness_budget,
        min(config.n_bootstrap, 500),
        config.seed,
        config.min_group,
    )
    oof = cross_val_predict(
        models.build("lightgbm", config.seed, tuning["lightgbm"]["best_params"]),
        X_tr,
        y_tr,
        groups=g_tr,
        cv=GroupKFold(config.cv_folds),
        method="predict_proba",
    )[:, 1]
    mitigation = {}
    for attribute in ("race", "age_band"):
        groups_tr = data.audit[attribute].iloc[train].reset_index(drop=True)
        groups_te = data.audit[attribute].iloc[test].reset_index(drop=True)
        big = groups_te.map(groups_te.value_counts()) >= config.min_group
        results = {}
        for rule in ("none", "selection", "tpr"):
            if rule == "none":
                flagged = metrics.flag_top(p_flag, config.fairness_budget)
            else:
                th = fairness.group_thresholds(oof, groups_tr, rule, config.fairness_budget, y_tr)
                th = {
                    k: th.get(k, float(np.quantile(oof, 1 - config.fairness_budget)))
                    for k in groups_te.unique()
                }
                flagged = fairness.apply_thresholds(p_flag, groups_te, th)
            table = fairness.group_table(
                y_te[big.to_numpy()],
                flagged[big.to_numpy()],
                p_flag[big.to_numpy()],
                groups_te[big],
            )
            overall = metrics.top_share_metrics(y_te, flagged)
            results[rule] = {
                "flagged": float(flagged.mean()),
                **overall,
                "tpr_gap": float(table["tpr"].max() - table["tpr"].min()),
                "selection_gap": float(table["selection"].max() - table["selection"].min()),
            }
        mitigation[attribute] = results
    return {
        "n_encounters": int(len(data.y)),
        "n_patients": int(len(np.unique(data.patient))),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_test_patients": int(codes.max() + 1),
        "readmission_rate": float(data.y.mean()),
        "tuning": tuning,
        "summary": summary,
        "paired": paired,
        "top_share": top,
        "decision_curve": curve,
        "leakage": leak,
        "importance": [
            {"feature": f, "mean_abs_shap": float(v)} for f, v in importance.head(10).items()
        ],
        "fairness": fair,
        "mitigation": mitigation,
        "mitigation_note": "Thresholds per group learned on out-of-fold training scores.",
    }
