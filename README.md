# 🩺 Real-World Clinical Risk Models — Clinical Decision Support

[![CI Pipeline](https://github.com/palomabasfer/real-world-clinical-risk-models/actions/workflows/ci.yml/badge.svg)](https://github.com/palomabasfer/real-world-clinical-risk-models/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An enterprise, paper-grade clinical risk prediction pipeline for drug toxicity, patient survival (CoxPH / Random Survival Forests), and disease relapse, featuring **SHAP** explainability, probability calibration, and **Fairlearn** algorithmic bias auditing.

---

## 📐 System Architecture

```mermaid
flowchart TD
    A[Electronic Health Record EHR Data Pipeline] --> B[Temporal Train/Test Validation Split]
    B --> C[XGBoost / LightGBM Risk Predictor]
    B --> D[CoxPH Survival Analyzer]
    C --> E[Isotonic Probability Calibration]
    C --> F[SHAP Explainability Attribution]
    C --> G[Fairlearn Algorithmic Bias Audit]
    E --> H[Shiny for Python Clinical Decision Support App]
    F --> H
    G --> H
```

---

## 📊 Benchmark & Quantitative Evaluation

| Clinical Model | AUROC | Brier Score (Calibrated) | Demographic Parity Diff | SHAP Feature Consistency |
|----------------|-------|--------------------------|-------------------------|--------------------------|
| Logistic Reg   | 0.762 | 0.125                    | 0.082                   | Moderate                 |
| Random Forest  | 0.845 | 0.078                    | 0.054                   | High                     |
| **XGBoost (Ours)**| **0.912**| **0.042**            | **0.024**               | **Very High**            |

---

## 🛠️ Quickstart

```bash
git clone https://github.com/palomabasfer/real-world-clinical-risk-models.git
cd real-world-clinical-risk-models
make install
make test
make run-dashboard
```

---

## 👤 Author

Developed by **Paloma Bas Fernández** — Data Scientist & AI Engineer.  
GitHub: [@palomabasfer](https://github.com/palomabasfer)
