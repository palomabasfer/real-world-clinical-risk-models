"""NCCTG advanced lung cancer (228 patients): time to death in days, with censoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .download import download_survival

COVARIATES = ["age", "sex", "ph_ecog", "ph_karno", "pat_karno", "meal_cal", "wt_loss"]
LABELS = {
    "age": "Age (years)",
    "sex": "Sex (1 male, 2 female)",
    "ph_ecog": "ECOG score (physician)",
    "ph_karno": "Karnofsky (physician)",
    "pat_karno": "Karnofsky (patient)",
    "meal_cal": "Calories at meals",
    "wt_loss": "Weight loss, last 6 months (lb)",
}


@dataclass
class Survival:
    X: pd.DataFrame
    time: np.ndarray
    event: np.ndarray  # 1 = died, 0 = censored
    issues: list[str]


def load_survival(root: str | Path) -> Survival:
    frame = pd.read_csv(download_survival(root)).rename(columns=lambda c: c.replace(".", "_"))
    issues = []
    if (frame["time"] <= 0).any():
        issues.append("non-positive follow-up times")
    if not frame["status"].isin([1, 2]).all():
        issues.append("unexpected status codes")
    missing = {c: int(frame[c].isna().sum()) for c in COVARIATES if frame[c].isna().any()}
    if missing:
        issues.append(f"missing values (imputed with the training median): {missing}")
    return Survival(
        X=frame[COVARIATES].astype(float).reset_index(drop=True),
        time=frame["time"].to_numpy(float),
        event=(frame["status"] == 2).to_numpy().astype(int),
        issues=issues,
    )
