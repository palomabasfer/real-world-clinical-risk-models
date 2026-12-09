from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from clinical_risk.data import FEATURES, load_readmission, load_survival
from clinical_risk.data.download import download_readmission
from clinical_risk.data.readmission import icd9_group
from clinical_risk.toy import toy_readmission, toy_survival


def test_icd9_groups():
    assert icd9_group("250.83") == "Diabetes"
    assert icd9_group("428") == "Circulatory" and icd9_group("486") == "Respiratory"
    assert icd9_group("V57") == "Other" and icd9_group("E884") == "Other"
    assert icd9_group(np.nan) == "Unknown" and icd9_group("not a code") == "Other"


def test_corrupted_download_is_rejected(tmp_path):
    (tmp_path / "diabetic_data.csv").write_text("not the real file")
    with pytest.raises(RuntimeError, match="Checksum"):
        download_readmission(tmp_path)


def test_toy_tables_follow_the_real_schema():
    toy = toy_readmission(100)
    assert list(toy.X.columns) == FEATURES and set(np.unique(toy.y)) <= {0, 1}
    assert list(toy_survival(50).X.columns)[:2] == ["age", "sex"]


@pytest.mark.skipif(not Path("data/raw/diabetic_data.csv").exists(), reason="run `make data`")
def test_real_readmission_data():
    data = load_readmission("data/raw")
    assert data.X.shape[1] == len(FEATURES) and 0.10 < data.y.mean() < 0.13
    assert not data.X.isna().any().any()
    assert not {"race", "gender"} & set(data.X.columns)
    assert len(np.unique(data.patient)) < len(data.y)  # several stays per patient
    assert set(pd.unique(data.audit["age_band"])) == {"<50", "50-69", "70+"}


@pytest.mark.skipif(not Path("data/raw/ncctg_lung.csv").exists(), reason="run `make data`")
def test_real_survival_data():
    data = load_survival("data/raw")
    assert data.X.shape == (228, 7) and data.event.sum() == 165
