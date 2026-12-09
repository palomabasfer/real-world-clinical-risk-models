import numpy as np

from clinical_risk import models
from clinical_risk.readmission_study import split_by_patient


def test_lace_like_matches_the_published_points(readmission):
    X = readmission.X.iloc[:3].copy()
    X["time_in_hospital"] = [1.0, 5.0, 20.0]
    X["admission_type"] = ["Emergency", "Elective", "Emergency"]
    X["number_diagnoses"] = [2.0, 6.0, 9.0]
    X["number_emergency"] = [0.0, 1.0, 9.0]
    assert models.lace_like(X).tolist() == [1 + 3 + 0 + 0, 4 + 0 + 2 + 1, 7 + 3 + 5 + 4]


def test_tree_contributions_add_up_to_the_model_score(readmission):
    X, y = readmission.X, readmission.y
    model = models.build("lightgbm", 0, {"model__n_estimators": 40}).fit(X, y)
    rows = X.iloc[:50]
    contrib = models.tree_contributions(model, rows)
    booster = model.named_steps["model"].booster_
    matrix = model.named_steps["prep"].transform(rows)
    bias = booster.predict(matrix, pred_contrib=True)[:, -1]
    raw = booster.predict(matrix, raw_score=True)
    assert np.allclose(contrib.sum(axis=1) + bias, raw, atol=1e-6)
    assert set(contrib.columns) == set(X.columns)


def test_split_never_puts_a_patient_on_both_sides(readmission):
    train, test = split_by_patient(readmission.patient, 0.2, 0)
    assert not set(readmission.patient[train]) & set(readmission.patient[test])
    assert len(train) + len(test) == len(readmission.y)
    assert (
        abs(len(np.unique(readmission.patient[test])) / len(np.unique(readmission.patient)) - 0.2)
        < 0.01
    )


def test_grouped_tuning_returns_a_usable_model(readmission):
    s = models.tune("logistic", readmission.X, readmission.y, readmission.patient, 3, 0, small=True)
    p = s.best_estimator_.predict_proba(readmission.X)[:, 1]
    assert 0 < p.min() < p.max() < 1
