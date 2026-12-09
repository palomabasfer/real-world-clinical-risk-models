"""Small invented tables with the real schema, for the smoke run and the tests only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data.readmission import CATEGORICAL, FEATURES, NUMERIC, Readmission
from .data.survival import COVARIATES, Survival

LEVELS = {
    "admission_type": ["Emergency", "Urgent", "Elective", "Other"],
    "admission_source": ["Emergency room", "Referral", "Transfer", "Other"],
    "discharge_to": ["Home", "Home health", "Facility", "Other"],
    "diagnosis_group": ["Circulatory", "Respiratory", "Diabetes", "Other"],
    "specialty": ["Unknown", "InternalMedicine", "Other"],
    "payer": ["Unknown", "MC", "Other"],
    "a1c": ["Not measured", "Norm", ">7", ">8"],
    "glucose": ["Not measured", "Norm", ">200"],
    "insulin": ["No", "Steady", "Up", "Down"],
    "metformin": ["No", "Steady", "Up", "Down"],
    "change": ["No", "Ch"],
    "diabetes_med": ["Yes", "No"],
}


def toy_readmission(n: int = 1500, seed: int = 0) -> Readmission:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({c: rng.integers(0, 6, n).astype(float) for c in NUMERIC})
    X["age_years"] = rng.choice(np.arange(15, 100, 10), n).astype(float)
    X["time_in_hospital"] = rng.integers(1, 15, n).astype(float)
    X["number_diagnoses"] = rng.integers(1, 10, n).astype(float)
    for c in CATEGORICAL:
        X[c] = rng.choice(LEVELS[c], n)
    logit = (
        -2.6
        + 0.12 * X["time_in_hospital"]
        + 0.35 * X["number_emergency"]
        + 0.4 * (X["discharge_to"] == "Facility")
    )
    y = (rng.random(n) < 1 / (1 + np.exp(-logit.to_numpy()))).astype(int)
    patient = rng.integers(0, n // 2, n)
    audit = pd.DataFrame(
        {
            "race": rng.choice(["Caucasian", "AfricanAmerican", "Hispanic"], n, p=[0.7, 0.2, 0.1]),
            "gender": rng.choice(["Female", "Male"], n),
            "age_band": pd.cut(
                X["age_years"], [0, 50, 70, 120], labels=["<50", "50-69", "70+"], right=False
            ).astype(str),
        }
    )
    return Readmission(X=X[FEATURES], y=y, patient=patient, audit=audit, issues=[])


def toy_survival(n: int = 150, seed: int = 0) -> Survival:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "age": rng.normal(62, 9, n),
            "sex": rng.integers(1, 3, n).astype(float),
            "ph_ecog": rng.integers(0, 4, n).astype(float),
            "ph_karno": rng.choice([60, 80, 90, 100], n).astype(float),
            "pat_karno": rng.choice([60, 80, 90, 100], n).astype(float),
            "meal_cal": rng.normal(930, 350, n),
            "wt_loss": rng.normal(10, 12, n),
        }
    )[COVARIATES]
    rate = 0.0035 * np.exp(0.5 * X["ph_ecog"] - 0.3 * (X["sex"] - 1) + 0.02 * (X["age"] - 62))
    t = rng.exponential(1 / rate)
    censor = rng.uniform(100, 1000, n)
    X.loc[rng.random(n) < 0.1, "meal_cal"] = np.nan
    return Survival(X=X, time=np.minimum(t, censor), event=(t <= censor).astype(int), issues=[])
