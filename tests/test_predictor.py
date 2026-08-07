import numpy as np
from src.models.risk_predictors import ClinicalRiskPredictor

def test_predictor():
    model = ClinicalRiskPredictor()
    probs = model.predict_proba(np.zeros((10, 5)))
    assert probs.shape == (10, 2)
    assert np.allclose(np.sum(probs, axis=1), 1.0)
