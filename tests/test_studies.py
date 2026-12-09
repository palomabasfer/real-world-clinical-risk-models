import json

import numpy as np

from clinical_risk.readmission_study import run_readmission
from clinical_risk.report import build_report
from clinical_risk.runner import is_done, run_all
from clinical_risk.survival_study import run_survival


def test_readmission_experiment_structure(readmission, tiny):
    r = run_readmission(tiny, readmission, small=True)
    assert set(r["summary"]) == {"logistic", "lightgbm", "lightgbm_cal", "lace"}
    assert "brier" not in r["summary"]["lace"] and r["summary"]["logistic"]["slope"] > 0
    assert len(r["top_share"]) == 3 * len(tiny.budgets) and len(r["decision_curve"]) == 2
    assert all(0 <= p["p_adjusted"] <= 1 for p in r["paired"])
    assert set(r["mitigation"]["race"]) == {"none", "selection", "tpr"}
    assert r["n_train"] + r["n_test"] == r["n_encounters"]


def test_survival_experiment_structure(survival, tiny):
    s = run_survival(tiny, survival, small=True)
    assert set(s["summary"]) == {"ecog", "age_sex", "karnofsky_ecog", "full"}
    assert all(0.3 < m["c_index"]["mean"] < 1 for m in s["summary"].values())
    assert sum(g["n"] for g in s["risk_groups"]["groups"].values()) == s["n_patients"]
    assert len(s["hazard_ratios"]) == 7 and all(0 <= h["p"] <= 1 for h in s["hazard_ratios"])


def test_runner_is_resumable_and_report_fills_the_readme(readmission, survival, tiny, tmp_path):
    run_all(tiny, readmission, survival, small=True)
    assert is_done(tiny, "readmission") and is_done(tiny, "survival")
    path = tmp_path / "results" / "survival.json"
    before = path.stat().st_mtime_ns
    run_all(tiny, readmission, survival, small=True)
    assert path.stat().st_mtime_ns == before
    readme = tmp_path / "README.md"
    readme.write_text("head\n<!-- RESULTS:START -->\nSTALE\n<!-- RESULTS:END -->\ntail\n")
    summary = build_report(tiny, readme)
    assert {"readmission", "survival", "findings"} <= set(summary)
    text = readme.read_text()
    assert text.startswith("head") and text.endswith("tail\n") and "STALE" not in text
    assert "Cox model" in text and json.loads((tmp_path / "results" / "summary.json").read_text())
    assert np.isfinite(summary["readmission"]["summary"]["lightgbm"]["auc"]["mean"])
