import numpy as np
from src.evaluation.isotonic_calibrator import IsotonicRiskCalibrator
from src.fairness.equalized_odds_auditor import audit_equalized_odds
from src.explainability.shap_force_plot import format_shap_force_payload

def test_calibrator():
    c = IsotonicRiskCalibrator()
    cal = c.calibrate(np.array([0.5, 0.8]))
    assert len(cal) == 2

def test_equalized_odds():
    diff = audit_equalized_odds(np.array([1, 1]), np.array([1, 0]), np.array([0, 1]))
    assert diff >= 0.0

def test_force_payload():
    p = format_shap_force_payload(0.5, {'age': 0.1})
    assert p['base_value'] == 0.5
