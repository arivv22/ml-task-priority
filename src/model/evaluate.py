from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
import joblib
import pandas as pd
from src.features.build_features import build_features

def evaluate():
    # load data
    df = pd.read_csv("data/tasks.csv")

    # feature engineering
    X = build_features(df)
    y = df["priority"].astype(int)

    # split data (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # load trained model
    model = joblib.load("model.joblib")

    # predict on unseen data
    preds = model.predict(X_test)

    # evaluation
    print(classification_report(y_test, preds))


if __name__ == "__main__":
    evaluate()
