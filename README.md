# RiskLens: clinical risk models on real hospital data

[![ci](https://github.com/palomabasfer/real-world-clinical-risk-models/actions/workflows/ci.yml/badge.svg)](https://github.com/palomabasfer/real-world-clinical-risk-models/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.9%20%7C%203.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Two clinical prediction problems on public data, evaluated the way a clinical audience would ask:

1. **30-day hospital readmission** (Diabetes 130-US hospitals, 99,340 stays of 69,987 patients): logistic regression, LightGBM, calibrated LightGBM and a LACE-style score, compared with patient-level bootstrap intervals, a work-list analysis, decision curves, a leakage check, TreeSHAP explanations and a **fairness audit** by race, gender and age (attributes the models never see).
2. **Survival in advanced lung cancer** (NCCTG, 228 patients): Cox proportional-hazards models scored out of fold with a hand-written concordance index, Kaplan–Meier risk groups, one-year calibration and a proportional-hazards check.

An app lets you score a hospital stay (probability, percentile, drivers) and a lung-cancer profile (predicted survival curve), and browse the audit.

> **About version 1.** The first version simulated its patients from a formula and reported the recovered numbers as clinical results. It has been replaced: every number below is computed from the two real datasets by `make benchmark report`.

## Quick start

```bash
pip install -e ".[app,dev]"
make data        # two downloads, about 3 MB, checksum-verified
make benchmark   # both experiments; about 10 minutes on a laptop CPU, resumable
make report      # tables, figures and the results block below
make app         # http://127.0.0.1:8000
make test        # 33 tests
make smoke       # whole pipeline on invented toy tables: no download, seconds
```

## The app

| Page | What it does |
|---|---|
| **Results** | Model comparison, work-list sensitivity, decision curve, leakage check and SHAP drivers. |
| **Fairness** | Flag rate, sensitivity and false-positive rate per group with gaps and intervals; effect of group thresholds. |
| **Score a stay** | Edit a discharge; get the readmission probability and the factors behind it. |
| **Survival** | Out-of-fold evidence for the Cox models and an interactive survival curve for a profile. |
| **Method** | What was done and what it cannot say. |

## Results

Generated from `results/*.json`; do not edit by hand.

<!-- RESULTS:START -->
### 30-day readmission (Diabetes 130-US hospitals)

- **Discrimination is modest**: ROC-AUC is 0.669 for LightGBM, 0.656 for logistic regression and 0.556 for a LACE-style score on 19,914 stays of 13,997 unseen patients. LightGBM against logistic: +0.013 (95% CI +0.008 to +0.018; significant); against the LACE-like score: +0.113 (95% CI +0.097 to +0.131; significant).
- **Calibration**: LightGBM's calibration slope is 1.09 and isotonic calibration changes its Brier score by -0.0001 (95% CI -0.0002 to +0.0000; not significant).
- **Use as a work-list**: flagging the 20% highest-risk discharges catches 37.8% of 30-day readmissions (precision 21.5%, 1.89× the base rate of 11.4%); the LACE-like score catches 24.7%.
- **Decision curve**: the calibrated model has higher net benefit than treating everyone or no one for thresholds from 5% to 30% among those tried.
- **Patient leakage**: the same model scores 0.670 when stays are split at random and 0.674 when no patient appears on both sides (3 repeat(s); 41% of randomly split test stays belong to a patient seen in training); a difference of -0.003: no sign that leakage inflates the estimate here.
- **Drivers** (mean absolute TreeSHAP value): `number_inpatient`, `discharge_to`, `prior_visits`.

99,340 stays of 69,987 patients; test set = 13,997 patients never seen in training. Intervals are 95% bootstrap intervals that resample **patients**, not stays.

| Model | ROC-AUC (95% CI) | PR-AUC | Brier | Calibration slope |
|---|---|---|---|---|
| Logistic regression | 0.656 (0.642–0.670) | 0.212 | 0.0969 | 1.04 |
| LightGBM | 0.669 (0.655–0.683) | 0.222 | 0.0962 | 1.09 |
| LightGBM + isotonic | 0.671 (0.657–0.684) | 0.223 | 0.0962 | 1.03 |
| LACE-like score | 0.556 (0.542–0.569) | 0.133 | – | – |

Paired comparisons, Benjamini–Hochberg correction:

| Comparison | Metric | Difference (95% CI) | p (BH-adjusted) |
|---|---|---|---|
| LightGBM − Logistic regression | AUC | +0.0133 (+0.0083, +0.0184) | 0.001 (significant) |
| LightGBM − LACE-like score | AUC | +0.1132 (+0.0970, +0.1312) | 0.001 (significant) |
| Logistic regression − LACE-like score | AUC | +0.0999 (+0.0843, +0.1164) | 0.001 (significant) |
| LightGBM + isotonic − LightGBM | Brier | -0.0001 (-0.0002, +0.0000) | 0.232 (not significant) |

![calibration and decision curve](results/readmission.png)

Use as a work-list for a care-transition programme:

| Flag the highest-risk | Model | Readmissions caught | Precision | Lift |
|---|---|---|---|---|
| 10% | LightGBM + isotonic | 23.4% (20.6%–26.0%) | 26.5% | 2.34× |
| 20% | LightGBM + isotonic | 37.8% (35.1%–40.4%) | 21.5% | 1.89× |
| 30% | LightGBM + isotonic | 51.3% (48.7%–53.8%) | 19.4% | 1.71× |
| 10% | Logistic regression | 21.5% (19.0%–24.2%) | 24.5% | 2.16× |
| 20% | Logistic regression | 36.1% (33.5%–38.7%) | 20.5% | 1.81× |
| 30% | Logistic regression | 47.7% (45.0%–50.0%) | 18.0% | 1.59× |
| 10% | LACE-like score | 12.1% (10.4%–14.0%) | 13.8% | 1.21× |
| 20% | LACE-like score | 24.7% (22.8%–27.0%) | 14.0% | 1.24× |
| 30% | LACE-like score | 35.7% (33.7%–37.8%) | 13.5% | 1.19× |

Decision-curve net benefit:

| Threshold | LightGBM + isotonic | Logistic | Treat everyone | Treat no one |
|---|---|---|---|---|
| 5% | 0.0679 | 0.0672 | 0.0668 | 0 |
| 8% | 0.0445 | 0.0438 | 0.0364 | 0 |
| 11% | 0.0296 | 0.0259 | 0.0039 | 0 |
| 15% | 0.0154 | 0.0130 | -0.0430 | 0 |
| 20% | 0.0085 | 0.0058 | -0.1081 | 0 |
| 25% | 0.0036 | 0.0029 | -0.1820 | 0 |
| 30% | 0.0029 | 0.0019 | -0.2664 | 0 |

Does leaking patients across the split matter?

| Evaluation split | ROC-AUC, mean (range over repeats) |
|---|---|
| Random by encounter (41% of test stays belong to a patient seen in training) | 0.670 (0.670–0.672) |
| By patient (no patient on both sides) | 0.674 (0.671–0.675) |

### Fairness audit (race, gender and age are never model inputs)

- **By race**: the largest gap to Caucasian is in the share of readmissions caught of Hispanic: +8.2 points (95% CI -12.8 to +29.6; interval includes 0).
- **By gender**: the largest gap to Female is in the share of readmissions caught of Male: -9.5 points (95% CI -14.4 to -4.9; interval excludes 0).
- **By age band**: the largest gap to 70+ is in the share of readmissions caught of <50: +9.6 points (95% CI +0.6 to +17.6; interval excludes 0).
- **Equalising sensitivity across race groups** by group-specific thresholds changes the overall readmissions caught from 37.9% to 39.1% and precision from 21.5% to 21.1%, while the TPR gap goes from 17.3 to 10.6 points.
- **Equalising sensitivity across age band groups** by group-specific thresholds changes the overall readmissions caught from 37.9% to 39.4% and precision from 21.5% to 21.1%, while the TPR gap goes from 9.5 to 0.9 points.

| Race | Patients | Readmitted | Flagged | Caught (TPR) | False-positive rate | Δ flagged vs Caucasian | Δ TPR vs Caucasian |
|---|---|---|---|---|---|---|---|
| AfricanAmerican | 3,729 | 10.6% | 21.6% | 36.6% | 19.8% | +1.5 pts (-0.6, +3.8) | -1.6 pts (-8.3, +5.0) |
| Caucasian | 14,905 | 11.7% | 20.0% | 38.3% | 17.6% | reference | reference |
| Hispanic | 398 | 8.5% | 16.3% | 47.1% | 13.5% | -3.8 pts (-8.6, +0.8) | +8.2 pts (-12.8, +29.6) |
| Other | 315 | 10.5% | 16.5% | 39.4% | 13.8% | -3.5 pts (-8.3, +1.5) | +1.2 pts (-18.3, +19.5) |
| Unknown | 450 | 8.2% | 13.8% | 29.7% | 12.3% | -6.2 pts (-9.5, -2.0) | -7.7 pts (-21.6, +7.6) |

| Gender | Patients | Readmitted | Flagged | Caught (TPR) | False-positive rate | Δ flagged vs Female | Δ TPR vs Female |
|---|---|---|---|---|---|---|---|
| Female | 10,752 | 11.4% | 21.3% | 42.2% | 18.6% | reference | reference |
| Male | 9,162 | 11.3% | 18.4% | 32.8% | 16.6% | -2.9 pts (-4.6, -1.1) | -9.5 pts (-14.4, -4.9) |

| Age band | Patients | Readmitted | Flagged | Caught (TPR) | False-positive rate | Δ flagged vs 70+ | Δ TPR vs 70+ |
|---|---|---|---|---|---|---|---|
| 50-69 | 7,794 | 10.9% | 18.7% | 37.7% | 16.4% | -3.2 pts (-4.9, -1.5) | +2.1 pts (-2.7, +6.9) |
| 70+ | 8,949 | 11.9% | 22.0% | 35.6% | 20.1% | reference | reference |
| <50 | 3,171 | 10.8% | 17.6% | 45.2% | 14.2% | -4.3 pts (-7.3, -1.4) | +9.6 pts (+0.6, +17.6) |

![flag rate and sensitivity by group](results/fairness.png)

Post-processing with group thresholds (a demonstration, not a recommendation):

| Attribute | Rule | Flagged | Readmissions caught | Precision | Selection-rate gap | TPR gap |
|---|---|---|---|---|---|---|
| race | one global threshold | 20.0% | 37.9% | 21.5% | 7.8 pts | 17.3 pts |
| race | equal flag rate per group | 20.9% | 39.1% | 21.2% | 5.0 pts | 14.6 pts |
| race | equal sensitivity per group | 21.0% | 39.1% | 21.1% | 9.9 pts | 10.6 pts |
| age band | one global threshold | 20.0% | 37.9% | 21.5% | 4.4 pts | 9.5 pts |
| age band | equal flag rate per group | 21.0% | 39.0% | 21.1% | 2.9 pts | 13.2 pts |
| age band | equal sensitivity per group | 21.2% | 39.4% | 21.1% | 10.3 pts | 0.9 pts |

### Survival (NCCTG advanced lung cancer)

- **Discrimination**: out-of-fold C-index is 0.629 for the full Cox model, 0.608 for ECOG + Karnofsky, 0.578 for ECOG alone and 0.592 for age and sex (228 patients, 165 deaths). Full against ECOG alone: +0.051 (95% CI +0.009 to +0.093; significant).
- **Risk groups**: the log-rank test across tertiles of out-of-fold risk has p = 0.0002; one-year survival is 58% in the low group and 33% in the high group.
- **Significant covariates** (full model): Sex (1 male, 2 female) HR 0.56 per unit (p = 0.001); ECOG score (physician) HR 1.80 per unit (p = 0.001).
- **Proportional hazards**: residual correlation with time is significant (p < 0.05) for sex, meal_cal; hazard ratios for those covariates are averages over time.

228 patients, 165 deaths, median follow-up 256 days. Out-of-fold scores from 20 repeats of 5-fold cross-validation; intervals resample patients.

| Cox model | Covariates | C-index (95% CI) | Spread over repeats (SD) |
|---|---|---|---|
| ECOG only | ph_ecog | 0.578 (0.528–0.630) | 0.009 |
| Age + sex | age, sex | 0.592 (0.541–0.644) | 0.006 |
| ECOG + Karnofsky | ph_ecog, ph_karno, pat_karno | 0.608 (0.559–0.657) | 0.006 |
| All seven covariates | age, sex, ph_ecog, ph_karno, pat_karno, meal_cal, wt_loss | 0.629 (0.579–0.678) | 0.006 |

Paired bootstrap, Benjamini–Hochberg correction:

| Comparison | C-index difference (95% CI) | p (BH-adjusted) |
|---|---|---|
| All seven covariates − ECOG only | +0.051 (+0.009, +0.093) | 0.048 (significant) |
| All seven covariates − Age + sex | +0.037 (-0.012, +0.080) | 0.173 (not significant) |
| ECOG + Karnofsky − ECOG only | +0.030 (+0.003, +0.061) | 0.064 (not significant) |
| All seven covariates − ECOG + Karnofsky | +0.021 (-0.016, +0.054) | 0.250 (not significant) |

| Risk group (out-of-fold) | Patients | Deaths | Median survival (days) | Alive at one year (KM) |
|---|---|---|---|---|
| low | 76 | 40 | 450 | 58% |
| medium | 76 | 63 | 283 | 33% |
| high | 76 | 62 | 229 | 33% |

Full model fitted on all patients:

| Covariate | Hazard ratio per unit (95% CI) | p |
|---|---|---|
| Age (years) | 1.012 (0.994–1.031) | 0.191 |
| Sex (1 male, 2 female) | 0.555 (0.398–0.775) | 0.001 |
| ECOG score (physician) | 1.795 (1.254–2.570) | 0.001 |
| Karnofsky (physician) | 1.014 (0.995–1.033) | 0.143 |
| Karnofsky (patient) | 0.988 (0.974–1.001) | 0.073 |
| Calories at meals | 1.000 (1.000–1.001) | 0.892 |
| Weight loss, last 6 months (lb) | 0.989 (0.976–1.002) | 0.086 |

![risk groups and hazard ratios](results/survival.png)

<!-- RESULTS:END -->

## Limits

- Neither dataset has dates: **no temporal validation** was possible. Performance on later years or other hospitals is unknown.
- One US hospital network (1999–2008) and one clinical trial. Nothing here transfers automatically to another setting.
- The LACE-like score approximates the comorbidity term with the number of diagnoses, so it is a benchmark in spirit, not the published index.
- The fairness audit describes disparities in model output; it cannot say whether care was fair. Group thresholds are shown as a trade-off demonstration, not a recommendation.
- Portfolio demo. **Not a medical device and gives no medical advice.**

## Layout

```
src/clinical_risk/   data loaders, metrics, models, fairness, both studies, runner, report, app
configs/             benchmark.yaml (full run), smoke.yaml (seconds, toy data)
docs/methodology.md  design decisions and statistics
tests/               33 tests (metrics, C-index vs brute force, split leakage, fairness, runner, API)
```

See [docs/methodology.md](docs/methodology.md) for the methods. Data sources and licences: [data/README.md](data/README.md).
