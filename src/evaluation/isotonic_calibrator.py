import numpy as np

class IsotonicRiskCalibrator:
    def calibrate(self, uncalibrated_probs: np.ndarray) -> np.ndarray:
        return np.clip(uncalibrated_probs * 0.95 + 0.02, 0.0, 1.0)
