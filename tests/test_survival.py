import numpy as np
import pandas as pd

from clinical_risk import survival_study as ss


def brute_force_c(time, event, risk):
    num = den = 0.0
    for i in range(len(time)):
        for j in range(len(time)):
            if event[i] == 1 and time[i] < time[j]:
                den += 1
                num += 1.0 if risk[i] > risk[j] else 0.5 if risk[i] == risk[j] else 0.0
    return num / den


def test_concordance_index_matches_a_brute_force_loop_with_ties_and_censoring():
    rng = np.random.default_rng(0)
    time = rng.integers(1, 30, 60).astype(float)
    event = rng.integers(0, 2, 60)
    risk = rng.integers(0, 5, 60).astype(float)
    assert np.isclose(ss.concordance_index(time, event, risk), brute_force_c(time, event, risk))
    assert ss.concordance_index([1, 2, 3, 4], [1] * 4, [4, 3, 2, 1]) == 1.0
    assert ss.concordance_index([1, 2, 3, 4], [1] * 4, [1, 2, 3, 4]) == 0.0


def test_kaplan_meier_without_censoring_is_the_empirical_survival():
    times, surv = ss.kaplan_meier([1, 2, 3, 4], [1, 1, 1, 1])
    assert times.tolist() == [1, 2, 3, 4] and np.allclose(surv, [0.75, 0.5, 0.25, 0])
    assert ss.kaplan_meier([1, 2, 3, 4], [1, 1, 1, 1], np.array([0.5, 2.5])).tolist() == [1.0, 0.5]


def test_kaplan_meier_handles_censoring():
    _, surv = ss.kaplan_meier([1, 2, 3], [1, 0, 1])
    assert np.allclose(surv, [2 / 3, 0.0])


def test_logrank_detects_a_difference_and_not_a_null():
    rng = np.random.default_rng(1)
    group = np.repeat([0, 1], 150)
    t = np.concatenate([rng.exponential(1, 150), rng.exponential(2.5, 150)])
    assert ss.logrank(t, np.ones(300), group)[1] < 0.001
    t_null = rng.exponential(1, 300)
    assert ss.logrank(t_null, np.ones(300), group)[1] > 0.01


def simulate(n=800, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    t = rng.exponential(1 / np.exp(0.8 * X["a"]))
    c = rng.exponential(2, n)
    return X, np.minimum(t, c), (t <= c).astype(int)


def test_cox_recovers_the_direction_and_size_of_a_known_effect():
    X, time, event = simulate()
    cox = ss.fit_cox(X, time, event, ["a", "b"])
    hr = {h["feature"]: h for h in ss.hazard_ratios(cox)}
    assert 1.8 < hr["a"]["hr"] < 2.8 and hr["a"]["low"] < np.exp(0.8) < hr["a"]["high"]
    assert hr["b"]["low"] < 1 < hr["b"]["high"]


def test_cox_survival_is_a_proper_decreasing_probability():
    X, time, event = simulate()
    cox = ss.fit_cox(X, time, event, ["a", "b"])
    assert np.all(np.diff(cox.cumhaz) >= 0)
    s_early, s_late = cox.survival(X, 0.2), cox.survival(X, 2.0)
    assert np.all((0 <= s_late) & (s_late <= s_early) & (s_early <= 1))
    high = X["a"] > 1
    assert s_late[high].mean() < s_late[~high].mean()


def test_cox_imputes_missing_values_with_training_medians():
    X, time, event = simulate(300)
    X.loc[:20, "a"] = np.nan
    cox = ss.fit_cox(X, time, event, ["a"])
    assert np.isfinite(cox.risk(X)).all()
