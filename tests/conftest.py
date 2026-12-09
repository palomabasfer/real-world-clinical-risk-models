import pytest

from clinical_risk.config import Config
from clinical_risk.toy import toy_readmission, toy_survival


@pytest.fixture(scope="session")
def readmission():
    return toy_readmission(2500, seed=1)


@pytest.fixture(scope="session")
def survival():
    return toy_survival(160, seed=1)


@pytest.fixture()
def tiny(tmp_path):
    return Config(
        results_dir=str(tmp_path / "results"),
        data_dir=str(tmp_path / "data"),
        cv_folds=3,
        n_bootstrap=30,
        min_group=40,
        shap_sample=200,
        leakage_repeats=1,
        budgets=(0.1, 0.3),
        thresholds=(0.1, 0.3),
        survival_folds=3,
        survival_repeats=2,
        survival_bootstrap=40,
    )
