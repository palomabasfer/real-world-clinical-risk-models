import pandas as pd

def temporal_train_test_split(df: pd.DataFrame, time_col: str, cutoff_date: str):
    train = df[df[time_col] < cutoff_date]
    test = df[df[time_col] >= cutoff_date]
    return train, test
