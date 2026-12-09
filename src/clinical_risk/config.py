"""Settings of the experiments. Strict: unknown keys in the YAML file are errors."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    data_dir: str = "data"
    results_dir: str = "results"
    seed: int = 0

    # Readmission
    test_size: float = 0.2
    cv_folds: int = 3
    n_bootstrap: int = 1000
    budgets: tuple = (0.1, 0.2, 0.3)  # share of discharges flagged for a care-transition programme
    thresholds: tuple = (0.05, 0.08, 0.11, 0.15, 0.2, 0.25, 0.3)  # decision-curve probabilities
    fairness_budget: float = 0.2
    min_group: int = 300  # smallest group audited
    shap_sample: int = 3000
    leakage_repeats: int = 3

    # Survival
    survival_folds: int = 5
    survival_repeats: int = 20
    horizon_days: int = 365
    survival_bootstrap: int = 1000

    def fingerprint(self) -> str:
        payload = dataclasses.asdict(self)
        for key in ("data_dir", "results_dir"):
            payload.pop(key)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def load_config(path: str | Path) -> Config:
    values = yaml.safe_load(Path(path).read_text()) or {}
    known = {f.name: f for f in dataclasses.fields(Config)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    for key, value in values.items():
        if isinstance(known[key].default, tuple):
            values[key] = tuple(value)
    return Config(**values)
