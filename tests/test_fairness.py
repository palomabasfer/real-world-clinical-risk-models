import numpy as np
import pandas as pd

from clinical_risk import fairness


def planted(n=6000, seed=0):
    """Group B is as sick as A but the score is worse at spotting its readmissions."""
    rng = np.random.default_rng(seed)
    group = rng.choice(["A", "B"], n, p=[0.6, 0.4])
    y = (rng.random(n) < 0.25).astype(int)
    shift = np.where(group == "A", 1.2, 0.3)
    score = rng.normal(0, 1, n) + shift * y
    return y, score, pd.DataFrame({"g": group}), np.arange(n)


def test_group_table_on_a_hand_checked_example():
    y = np.array([1, 1, 0, 0, 1, 0])
    flagged = np.array([True, False, True, False, True, True])
    groups = pd.Series(["a", "a", "a", "b", "b", "b"])
    t = fairness.group_table(y, flagged, np.zeros(6), groups)
    assert t.loc["a", "selection"] == 2 / 3 and t.loc["a", "tpr"] == 0.5 and t.loc["a", "fpr"] == 1
    assert t.loc["b", "tpr"] == 1 and t.loc["b", "ppv"] == 0.5


def test_audit_finds_a_planted_sensitivity_gap():
    y, score, frame, codes = planted()
    result = fairness.audit(y, score, frame, codes, budget=0.25, draws=200, seed=0, min_group=100)
    gap = result["attributes"]["g"]["gaps"]["B"]["tpr"]
    assert result["attributes"]["g"]["reference"] == "A"
    assert gap["mean"] < -0.1 and gap["high"] < 0 and gap["p"] < 0.05


def test_selection_rule_equalises_flag_rates_and_tpr_rule_equalises_sensitivity():
    y, score, frame, _ = planted(20000)
    g = frame["g"]
    th = fairness.group_thresholds(score, g, "selection", 0.25)
    flagged = fairness.apply_thresholds(score, g, th)
    rates = [flagged[(g == k).to_numpy()].mean() for k in ("A", "B")]
    assert abs(rates[0] - rates[1]) < 0.01
    th = fairness.group_thresholds(score, g, "tpr", 0.25, y)
    flagged = fairness.apply_thresholds(score, g, th)
    tpr = [flagged[((g == k) & (y == 1)).to_numpy()].mean() for k in ("A", "B")]
    assert abs(tpr[0] - tpr[1]) < 0.02


def test_small_groups_are_not_audited():
    y, score, frame, codes = planted(1000)
    frame["g"] = np.where(np.arange(1000) < 20, "tiny", frame["g"])
    result = fairness.audit(y, score, frame, codes, 0.25, 20, 0, min_group=100)
    assert "tiny" not in result["attributes"]["g"]["groups"]
