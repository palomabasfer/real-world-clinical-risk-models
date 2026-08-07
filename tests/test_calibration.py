import numpy as np
from src.evaluation.calibration import CalibrationEvaluator

def test_calibration():
    evaluator = CalibrationEvaluator()
    res = evaluator.evaluate_calibration(np.array([1, 0, 1]), np.array([0.9, 0.1, 0.8]))
    assert 'brier_score' in res
    assert res['brier_score'] < 0.1
