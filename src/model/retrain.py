import pandas as pd
import joblib
from datetime import datetime, timezone
from lightgbm import LGBMClassifier
from src.features.build_features import build_features
from pathlib import Path

def retrain():
    # load training data (baseline)
    df = pd.read_csv("data/tasks.csv")

    X = build_features(df)
    y = df["priority"].astype(int)

    model = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        class_weight="balanced"
    )

    model.fit(X, y)

    # versioning
    Path("models").mkdir(exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    versioned_path = f"models/model_{timestamp}.joblib"

    joblib.dump(model, versioned_path)
    joblib.dump(model, "model.joblib")

    print(f"[INFO] New model trained: {versioned_path}")

if __name__ == "__main__":
    retrain()
