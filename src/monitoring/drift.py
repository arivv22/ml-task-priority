import json
import pandas as pd
from scipy.stats import ks_2samp
from pathlib import Path

FEATURES = [
    "estimated_minutes",
    "days_until_deadline",
    "past_delay_ratio",
    "tasks_in_backlog",
    "day_of_week",
]

ALPHA = 0.05  # significance level


def load_production_data(log_path="logs/predictions.jsonl"):
    records = []

    if not Path(log_path).exists():
        raise FileNotFoundError("No production log found")

    with open(log_path) as f:
        for line in f:
            record = json.loads(line)
            records.append(record["input"])

    return pd.DataFrame(records)


def detect_drift(reference_df, production_df):
    report = {}

    for feature in FEATURES:
        stat, p_value = ks_2samp(
            reference_df[feature],
            production_df[feature]
        )

        report[feature] = {
            "p_value": round(float(p_value), 6),
            "drift_detected": bool(p_value < ALPHA)
        }

    return report


def run_drift_detection():
    reference_df = pd.read_csv("data/tasks.csv")
    production_df = load_production_data()

    report = detect_drift(reference_df, production_df)

    Path("reports").mkdir(exist_ok=True)
    output_path = Path("reports/drift_report.json")

    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    print("Drift detection completed")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run_drift_detection()
