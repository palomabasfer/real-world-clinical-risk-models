"""What the app does, independent of HTTP: score a hospital stay and a lung-cancer patient."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .. import models
from ..config import Config
from ..data import FEATURES, load_readmission, load_survival
from ..data.readmission import CATEGORICAL, NUMERIC
from ..data.survival import COVARIATES, LABELS
from ..survival_study import Cox, fit_cox

STAY_LABELS = {
    "age_years": "Age (years)",
    "time_in_hospital": "Days in hospital",
    "num_lab_procedures": "Lab tests",
    "num_procedures": "Procedures",
    "num_medications": "Medications given",
    "number_outpatient": "Outpatient visits, past year",
    "number_emergency": "Emergency visits, past year",
    "number_inpatient": "Inpatient stays, past year",
    "number_diagnoses": "Diagnoses recorded",
    "prior_visits": "Prior visits",
    "drugs_taken": "Diabetes drugs taken",
    "drugs_changed": "Diabetes drugs changed",
    "admission_type": "Admission type",
    "admission_source": "Admission source",
    "discharge_to": "Discharged to",
    "diagnosis_group": "Main diagnosis",
    "specialty": "Specialty",
    "payer": "Payer",
    "a1c": "HbA1c result",
    "glucose": "Glucose serum",
    "insulin": "Insulin",
    "metformin": "Metformin",
    "change": "Medication changed",
    "diabetes_med": "On diabetes medication",
}
INPUTS = [f for f in FEATURES if f != "prior_visits"]  # prior visits is the sum of three inputs
MAIN = [
    "age_years",
    "time_in_hospital",
    "number_inpatient",
    "number_emergency",
    "number_outpatient",
    "number_diagnoses",
    "num_medications",
    "discharge_to",
    "admission_type",
    "diagnosis_group",
    "a1c",
    "insulin",
]
SURVIVAL_RANGE = {
    "age": (30, 90),
    "ph_ecog": (0, 3),
    "ph_karno": (50, 100),
    "pat_karno": (30, 100),
    "meal_cal": (100, 2600),
    "wt_loss": (-30, 70),
}


class AppError(ValueError):
    """A problem the user can fix: shown as a message, not a crash."""


class AppService:
    def __init__(self, config: Config, root: Path, factory=None):
        self.root = Path(root)
        self.config = replace(
            config,
            results_dir=str(self.root / config.results_dir),
            data_dir=str(self.root / config.data_dir / "raw"),
        )
        self.factory = factory or self._default_factory
        self._state = None

    def _default_factory(self, config: Config):
        readmission, survival = load_readmission(config.data_dir), load_survival(config.data_dir)
        saved = json.loads((Path(config.results_dir) / "readmission.json").read_text())
        params = saved["tuning"]["lightgbm"]["best_params"]
        model = models.build("lightgbm", config.seed, params).fit(readmission.X, readmission.y)
        cox = fit_cox(survival.X, survival.time, survival.event, COVARIATES)
        return readmission, survival, model, cox

    def _ready(self):
        if self._state is None:
            try:
                readmission, survival, model, cox = self.factory(self.config)
            except FileNotFoundError as error:
                raise AppError(
                    "Run `make data benchmark` first: the app needs the datasets and "
                    "results/readmission.json."
                ) from error
            X = readmission.X
            reference = {
                c: (X[c].median() if c in NUMERIC else X[c].mode().iloc[0]) for c in FEATURES
            }
            probabilities = model.predict_proba(X)[:, 1]
            self._state = {
                "readmission": readmission,
                "survival": survival,
                "model": model,
                "cox": cox,
                "reference": reference,
                "base_rate": float(readmission.y.mean()),
                "population": np.sort(probabilities),
                "flag_threshold": float(
                    np.quantile(probabilities, 1 - self.config.fairness_budget)
                ),
                "cox_risk": np.sort(cox.risk(survival.X)),
            }
        return self._state

    # ------------------------------------------------------------- reads
    def results(self) -> dict:
        path = Path(self.config.results_dir) / "summary.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def meta(self) -> dict:
        return {"budget": self.config.fairness_budget, "horizon_days": self.config.horizon_days}

    def schema(self) -> dict:
        state = self._ready()
        X, ref = state["readmission"].X, state["reference"]
        stay = []
        for name in INPUTS:
            if name in NUMERIC:
                top = float(X[name].quantile(0.999))
                stay.append(
                    {
                        "name": name,
                        "label": STAY_LABELS[name],
                        "type": "number",
                        "min": float(X[name].min()),
                        "max": float(np.ceil(top)),
                        "default": float(ref[name]),
                        "main": name in MAIN,
                    }
                )
            else:
                options = sorted(X[name].unique().tolist())
                stay.append(
                    {
                        "name": name,
                        "label": STAY_LABELS[name],
                        "type": "choice",
                        "options": options,
                        "default": ref[name],
                        "main": name in MAIN,
                    }
                )
        survival = state["survival"].X
        patient = []
        for name in COVARIATES:
            if name == "sex":
                patient.append(
                    {
                        "name": name,
                        "label": "Sex",
                        "type": "choice",
                        "options": ["Male", "Female"],
                        "default": "Male",
                    }
                )
                continue
            low, high = SURVIVAL_RANGE[name]
            patient.append(
                {
                    "name": name,
                    "label": LABELS[name],
                    "type": "number",
                    "min": low,
                    "max": high,
                    "default": float(survival[name].median()),
                }
            )
        return {
            "stay": stay,
            "patient": patient,
            "base_rate": state["base_rate"],
            "n_stays": int(len(X)),
        }

    # ---------------------------------------------------------- readmission
    def _stay_row(self, values: dict) -> pd.DataFrame:
        state = self._ready()
        row = {}
        for name in FEATURES:
            row[name] = values.get(name, state["reference"][name])
        try:
            for name in NUMERIC:
                if name != "prior_visits":
                    row[name] = float(row[name])
        except (TypeError, ValueError) as error:
            raise AppError("Numeric fields must be numbers.") from error
        if not 0 <= row["age_years"] <= 110 or not 1 <= row["time_in_hospital"] <= 60:
            raise AppError("Age must be 0–110 years and the stay 1–60 days.")
        if any(row[n] < 0 for n in NUMERIC if n != "prior_visits"):
            raise AppError("Counts cannot be negative.")
        for name in CATEGORICAL:
            if row[name] not in state["readmission"].X[name].unique():
                raise AppError(f"Unknown value for {name}: {row[name]}")
        row["prior_visits"] = (
            row["number_outpatient"] + row["number_emergency"] + row["number_inpatient"]
        )
        return pd.DataFrame([row])[FEATURES]

    def readmission(self, stay: dict) -> dict:
        state = self._ready()
        row = self._stay_row(stay)
        p = float(state["model"].predict_proba(row)[:, 1][0])
        contrib = models.tree_contributions(state["model"], row).iloc[0]
        drivers = [
            {"feature": STAY_LABELS[f], "value": str(row[f].iloc[0]), "contribution": float(v)}
            for f, v in contrib.sort_values(key=abs, ascending=False).items()
            if abs(v) > 0.005
        ]
        return {
            "probability": p,
            "base_rate": state["base_rate"],
            "relative_risk": p / state["base_rate"],
            "percentile": float(np.searchsorted(state["population"], p) / len(state["population"])),
            "flagged": bool(p >= state["flag_threshold"]),
            "flag_threshold": state["flag_threshold"],
            "budget": self.config.fairness_budget,
            "drivers": drivers[:8],
        }

    # ------------------------------------------------------------- survival
    def survival(self, patient: dict) -> dict:
        state = self._ready()
        cox: Cox = state["cox"]
        row = {}
        for name in COVARIATES:
            default = float(state["survival"].X[name].median())
            value = patient.get(name, default)
            if name == "sex":
                value = 2.0 if value in ("Female", 2, 2.0) else 1.0
            try:
                row[name] = float(value)
            except (TypeError, ValueError) as error:
                raise AppError("Covariates must be numbers.") from error
            if (
                name != "sex"
                and not SURVIVAL_RANGE[name][0] <= row[name] <= SURVIVAL_RANGE[name][1]
            ):
                raise AppError(
                    f"{LABELS[name]} must be between {SURVIVAL_RANGE[name][0]} and "
                    f"{SURVIVAL_RANGE[name][1]}."
                )
        frame = pd.DataFrame([row])[COVARIATES]
        horizon = float(self.config.horizon_days)
        grid = np.linspace(0, float(state["survival"].time.max()), 60)
        curve = [float(cox.survival(frame, t)[0]) if t > 0 else 1.0 for t in grid]
        below = [t for t, s in zip(grid, curve) if s <= 0.5]
        score = float(cox.risk(frame)[0])
        rank = float(np.searchsorted(state["cox_risk"], score) / len(state["cox_risk"]))
        return {
            "grid": [float(t) for t in grid],
            "survival": curve,
            "survival_at_horizon": float(cox.survival(frame, horizon)[0]),
            "horizon_days": int(horizon),
            "median_days": float(below[0]) if below else None,
            "hazard_vs_average": float(np.exp(score)),
            "risk_percentile": rank,
            "group": "low" if rank < 1 / 3 else "medium" if rank < 2 / 3 else "high",
        }
