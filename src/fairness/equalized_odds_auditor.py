import numpy as np

def audit_equalized_odds(y_true: np.ndarray, y_pred: np.ndarray, group: np.ndarray) -> float:
    tpr_g0 = np.mean(y_pred[(y_true == 1) & (group == 0)])
    tpr_g1 = np.mean(y_pred[(y_true == 1) & (group == 1)])
    return float(round(abs(tpr_g0 - tpr_g1), 4))
