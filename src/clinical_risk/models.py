"""Pipelines, grouped hyper-parameter search, calibration and the LACE-like benchmark score."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data.readmission import CATEGORICAL, NUMERIC

TUNED = ("logistic", "lightgbm")


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )


def estimator(name: str, seed: int, **params):
    if name == "logistic":
        return LogisticRegression(max_iter=3000, **params)
    if name == "lightgbm":
        base = {
            "min_child_samples": 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "verbose": -1,
            "random_state": seed,
        }
        return LGBMClassifier(**{**base, **params})
    raise ValueError(f"Unknown model: {name}")


def build(name: str, seed: int, params: dict | None = None) -> Pipeline:
    params = {k.split("__", 1)[1]: v for k, v in (params or {}).items()}
    return Pipeline([("prep", preprocessor()), ("model", estimator(name, seed, **params))])


def grid(name: str, small: bool = False) -> dict:
    full = {
        "logistic": {"model__C": [0.01, 0.1, 1.0]},
        "lightgbm": {
            "model__num_leaves": [7, 15, 31],
            "model__learning_rate": [0.03, 0.06],
            "model__n_estimators": [150, 300],
        },
    }[name]
    return {k: v[:1] for k, v in full.items()} if small else full


def tune(name: str, X, y, groups, folds: int, seed: int, small: bool = False) -> GridSearchCV:
    """Grid search scored by log loss, with folds that never split a patient."""
    search = GridSearchCV(
        build(name, seed), grid(name, small), scoring="neg_log_loss", cv=GroupKFold(folds)
    )
    return search.fit(X, y, groups=groups)


def calibrated(model: Pipeline, X, y, groups, folds: int) -> CalibratedClassifierCV:
    splits = list(GroupKFold(folds).split(X, y, groups))
    return CalibratedClassifierCV(model, method="isotonic", cv=splits).fit(X, y)


def lace_like(X: pd.DataFrame) -> np.ndarray:
    """A LACE-style score: Length of stay, Acuity of admission, Comorbidity, Emergency visits.
    L, A and E follow the published index; the dataset has no Charlson score, so C is replaced by
    a proxy based on the number of diagnoses. Higher means higher risk."""
    stay = X["time_in_hospital"].to_numpy()
    length = np.select(
        [stay < 1, stay == 1, stay == 2, stay == 3, stay <= 6, stay <= 13],
        [0, 1, 2, 3, 4, 5],
        default=7,
    )
    acute = np.where(X["admission_type"].to_numpy() == "Emergency", 3, 0)
    dx = X["number_diagnoses"].to_numpy()
    comorbidity = np.select([dx <= 3, dx <= 5, dx <= 7, dx == 8], [0, 1, 2, 3], default=5)
    emergency = np.minimum(X["number_emergency"].to_numpy(), 4)
    return (length + acute + comorbidity + emergency).astype(float)


def tree_contributions(model: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Exact TreeSHAP contributions (log-odds) per original feature, from LightGBM itself."""
    prep, booster = model.named_steps["prep"], model.named_steps["model"].booster_
    matrix = prep.transform(X)
    raw = booster.predict(matrix, pred_contrib=True)[:, :-1]
    names = prep.get_feature_names_out()
    out = {}
    for column, name in zip(range(raw.shape[1]), names):
        kind, _, rest = name.partition("__")
        original = (
            rest if kind == "num" else next(c for c in CATEGORICAL if rest.startswith(c + "_"))
        )
        out[original] = out.get(original, 0) + raw[:, column]
    return pd.DataFrame(out, index=X.index)
