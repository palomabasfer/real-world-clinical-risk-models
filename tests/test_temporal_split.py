import pandas as pd
from src.evaluation.temporal_split import temporal_train_test_split

def test_split():
    df = pd.DataFrame({'date': ['2025-01-01', '2026-01-01'], 'val': [1, 2]})
    train, test = temporal_train_test_split(df, 'date', '2025-12-31')
    assert len(train) == 1
    assert len(test) == 1
