"""Diabetes 130-US hospitals (1999-2008): 30-day readmission after a hospital stay."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .download import download_readmission

# Discharged to death or hospice: these patients cannot be readmitted.
NOT_AT_RISK = {11, 13, 14, 19, 20, 21}
DRUGS = [
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
]
NUMERIC = [
    "age_years",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
    "prior_visits",
    "drugs_taken",
    "drugs_changed",
]
CATEGORICAL = [
    "admission_type",
    "admission_source",
    "discharge_to",
    "diagnosis_group",
    "specialty",
    "payer",
    "a1c",
    "glucose",
    "insulin",
    "metformin",
    "change",
    "diabetes_med",
]
FEATURES = NUMERIC + CATEGORICAL
# Used to audit the model, never as predictors.
AUDIT = ["race", "gender", "age_band"]


@dataclass
class Readmission:
    X: pd.DataFrame
    y: np.ndarray
    patient: np.ndarray
    audit: pd.DataFrame
    issues: list[str]


def icd9_group(code) -> str:
    if pd.isna(code):
        return "Unknown"
    code = str(code)
    if code.startswith(("V", "E")):
        return "Other"
    try:
        value = float(code)
    except ValueError:
        return "Other"
    if int(value) == 250:
        return "Diabetes"
    ranges = [
        (390, 459, "Circulatory"),
        (785, 785, "Circulatory"),
        (460, 519, "Respiratory"),
        (786, 786, "Respiratory"),
        (520, 579, "Digestive"),
        (787, 787, "Digestive"),
        (580, 629, "Genitourinary"),
        (788, 788, "Genitourinary"),
        (800, 999, "Injury"),
        (710, 739, "Musculoskeletal"),
        (140, 239, "Neoplasms"),
    ]
    for low, high, name in ranges:
        if low <= int(value) <= high:
            return name
    return "Other"


def _map(series: pd.Series, groups: dict, default: str) -> pd.Series:
    lookup = {i: name for name, ids in groups.items() for i in ids}
    return series.map(lookup).fillna(default)


def _top(series: pd.Series, n: int) -> pd.Series:
    keep = series.value_counts().index[:n]
    return series.where(series.isin(keep), "Other")


def validate(frame: pd.DataFrame) -> list[str]:
    issues = []
    if frame["encounter_id"].duplicated().any():
        issues.append("duplicated encounter ids")
    if not frame["readmitted"].isin(["NO", ">30", "<30"]).all():
        issues.append("unexpected readmission labels")
    share = frame["weight"].isna().mean()
    issues.append(f"weight is missing for {share:.0%} of encounters and is not used")
    return issues


def prepare(frame: pd.DataFrame) -> Readmission:
    issues = validate(frame)
    at_risk = ~frame["discharge_disposition_id"].isin(NOT_AT_RISK) & (
        frame["gender"] != "Unknown/Invalid"
    )
    issues.append(
        f"{int((~at_risk).sum()):,} encounters excluded (death or hospice, invalid gender)"
    )
    f = frame[at_risk].reset_index(drop=True)
    out = pd.DataFrame(index=f.index)
    out["age_years"] = f["age"].str.extract(r"\[(\d+)")[0].astype(float) + 5
    for column in (
        "time_in_hospital",
        "num_lab_procedures",
        "num_procedures",
        "num_medications",
        "number_outpatient",
        "number_emergency",
        "number_inpatient",
        "number_diagnoses",
    ):
        out[column] = f[column].astype(float)
    out["prior_visits"] = f[["number_outpatient", "number_emergency", "number_inpatient"]].sum(
        axis=1
    )
    out["drugs_taken"] = (f[DRUGS] != "No").sum(axis=1).astype(float)
    out["drugs_changed"] = f[DRUGS].isin(["Up", "Down"]).sum(axis=1).astype(float)
    out["admission_type"] = _map(
        f["admission_type_id"], {"Emergency": [1], "Urgent": [2], "Elective": [3]}, "Other"
    )
    out["admission_source"] = _map(
        f["admission_source_id"],
        {"Emergency room": [7], "Referral": [1, 2, 3], "Transfer": [4, 5, 6, 10, 18, 22, 25, 26]},
        "Other",
    )
    out["discharge_to"] = _map(
        f["discharge_disposition_id"],
        {"Home": [1], "Home health": [6, 8], "Facility": [2, 3, 4, 5, 22, 23, 24, 27, 28, 29, 30]},
        "Other",
    )
    out["diagnosis_group"] = f["diag_1"].map(icd9_group)
    out["specialty"] = _top(f["medical_specialty"].fillna("Unknown"), 12)
    out["payer"] = _top(f["payer_code"].fillna("Unknown"), 6)
    out["a1c"] = f["A1Cresult"].fillna("Not measured")
    out["glucose"] = f["max_glu_serum"].fillna("Not measured")
    out["insulin"] = f["insulin"]
    out["metformin"] = f["metformin"]
    out["change"] = f["change"]
    out["diabetes_med"] = f["diabetesMed"]
    bands = pd.cut(out["age_years"], [0, 50, 70, 120], labels=["<50", "50-69", "70+"], right=False)
    audit = pd.DataFrame(
        {
            "race": f["race"].fillna("Unknown"),
            "gender": f["gender"],
            "age_band": bands.astype(str),
        }
    )
    return Readmission(
        X=out[FEATURES],
        y=(f["readmitted"] == "<30").to_numpy().astype(int),
        patient=f["patient_nbr"].to_numpy(),
        audit=audit,
        issues=issues,
    )


def load_readmission(root: str | Path) -> Readmission:
    frame = pd.read_csv(download_readmission(root), na_values="?", low_memory=False)
    return prepare(frame)
