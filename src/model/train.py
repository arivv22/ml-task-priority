import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from src.features.build_features import build_features

def train():
    df = pd.read_csv("data/tasks.csv")

    X = build_features(df)
    y = df["priority"].astype(int)

    #why using lightGBM -> cause more stable for small dataset
    # -> quick and scalable
    model = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        class_weight="balanced"
    )

    model.fit(X, y)
    joblib.dump(model, "model.joblib")

if __name__ == "__main__":
    train()
