import numpy as np
from src.explainability.shap_explainer import SHAPClinicalExplainer

def test_shap():
    explainer = SHAPClinicalExplainer()
    shaps = explainer.explain_patient(['age', 'bmi', 'hba1c'], np.array([60, 28, 7.5]))
    assert 'age' in shaps
    assert len(shaps) == 3
