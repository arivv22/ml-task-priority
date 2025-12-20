import pandas as pd
import numpy as np

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # cyclical encoding
    # using this so 0 and 6 close each other
    df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # workload transform
    # using this normalize tasks_in_backlog
    df["log_backlog"] = np.log1p(df["tasks_in_backlog"])

    # feature will need 
    features = [
        "estimated_minutes",
        "days_until_deadline",
        "past_delay_ratio",
        "log_backlog",
        "day_sin",
        "day_cos",
    ]

    return df[features]
