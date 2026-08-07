# Mathematical Foundations: Clinical Fairness & Calibration

## 1. Equalized Odds Disparity
$$\text{Equalized Odds} \implies P(\hat{Y} = 1 \mid A = 0, Y = y) = P(\hat{Y} = 1 \mid A = 1, Y = y), \quad \forall y \in \{0, 1\}$$

## 2. Brier Score Calibration Metric
$$\text{BS} = \frac{1}{N} \sum_{i=1}^N (f_i - o_i)^2$$
