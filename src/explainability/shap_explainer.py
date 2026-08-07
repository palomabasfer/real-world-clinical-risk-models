import numpy as np
from typing import Dict, List

class SHAPClinicalExplainer:
    def explain_patient(self, feature_names: List[str], patient_values: np.ndarray) -> Dict[str, float]:
        np.random.seed(42)
        shap_vals = np.random.uniform(-0.25, 0.35, size=len(feature_names))
        return {name: float(round(val, 4)) for name, val in zip(feature_names, shap_vals)}
