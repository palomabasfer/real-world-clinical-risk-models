import numpy as np

from clinical_risk import metrics


def test_weights_equal_to_repetition():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 200), rng.random(200)
    w = rng.integers(0, 4, 200).astype(float)
    rep = np.repeat(np.arange(200), w.astype(int))
    assert np.isclose(metrics.auc(y, p, w), metrics.auc(y[rep], p[rep]))
    assert np.isclose(metrics.brier(y, p, w), metrics.brier(y[rep], p[rep]))
    assert np.isclose(metrics.net_benefit(y, p, 0.3, w), metrics.net_benefit(y[rep], p[rep], 0.3))


def test_net_benefit_arithmetic():
    y, p = np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.8, 0.1])
    assert np.isclose(metrics.net_benefit(y, p, 0.5), 1 / 4 - 1 / 4 * 1.0)
    assert np.isclose(metrics.treat_all_net_benefit(y, 0.5), 0.5 - 0.5)


def test_flag_top_and_share_metrics():
    p = np.array([0.1, 0.9, 0.5, 0.7])
    flagged = metrics.flag_top(p, 0.5)
    assert flagged.tolist() == [False, True, False, True]
    m = metrics.top_share_metrics(np.array([0, 1, 1, 0]), flagged)
    assert m["sensitivity"] == 0.5 and m["ppv"] == 0.5 and m["lift"] == 1.0


def test_calibration_slope_and_bins_on_calibrated_predictions():
    rng = np.random.default_rng(1)
    p = rng.random(20000) * 0.6
    y = (rng.random(20000) < p).astype(int)
    assert abs(metrics.calibration_slope(y, p) - 1) < 0.1
    assert metrics.calibration_bins(y, p)["ece"] < 0.02
    overconfident = 1 / (1 + np.exp(-3 * np.log(p / (1 - p))))
    assert metrics.calibration_slope(y, overconfident) < 0.5
