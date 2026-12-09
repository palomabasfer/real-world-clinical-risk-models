# Methodology

## Readmission
- **Cohort**: 101,766 encounters; stays ending in death or hospice discharge and three invalid-gender rows are removed (99,340 remain). Target: readmitted within 30 days (11.4%).
- **Split by patient**: patients appear several times, so a 80/20 split is made on patient id. A leakage experiment compares it with a random split by encounter.
- **Features**: 12 numeric and 12 categorical clinical/administrative variables. Race, gender and age band are never inputs (age in years is).
- **Models**: logistic regression and LightGBM tuned by grouped 3-fold grid search on log loss; isotonic calibration fitted with grouped folds; LACE-like score (length of stay, acuity, comorbidity proxy, emergency visits).
- **Uncertainty**: a patient-cluster bootstrap (resample patients, weight their stays) drives every interval and paired test; p-values are Benjamini–Hochberg adjusted.
- **Utility**: sensitivity, precision and lift when the top 10/20/30% are flagged; decision-curve net benefit against flag-everyone and flag-no-one.
- **Explanations**: LightGBM TreeSHAP values, summed over the one-hot columns of each original feature.
- **Fairness**: group table (flag rate, TPR, FPR, PPV, AUC, calibration), gaps against the largest group with bootstrap intervals, and post-processing with per-group thresholds learned on out-of-fold training scores.

## Survival
- Cox PH (Breslow ties, statsmodels) on standardised covariates; missing values imputed with training medians.
- Out-of-fold risk from repeated plain K-fold (5 folds, 20 repeats); the C-index is Harrell's, implemented here and tested against a brute-force loop.
- Intervals and paired differences resample patients; tertiles of out-of-fold risk give Kaplan–Meier curves and a multi-group log-rank test.
- One-year calibration compares predicted survival (Breslow baseline) with Kaplan–Meier per quintile; proportional hazards is checked with Schoenfeld-residual trend tests.
