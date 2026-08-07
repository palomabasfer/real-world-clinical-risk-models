import numpy as np
from src.models.survival_analysis import CoxSurvivalAnalyzer

def test_survival():
    analyzer = CoxSurvivalAnalyzer()
    times = np.array([0, 12, 24, 36, 48])
    surv = analyzer.predict_survival_function(np.zeros((1, 5)), times)
    assert len(surv) == 5
    assert surv[0] >= surv[-1]
