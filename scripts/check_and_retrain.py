import json
import subprocess

DRIFT_REPORT = "reports/drift_report.json"

def should_retrain(report: dict) -> bool:
    # retrain jika minimal 1 fitur drift
    return any(
        feature["drift_detected"] 
        for feature in report.values()
    )

def main():
    with open(DRIFT_REPORT) as f:
        report = json.load(f)

    if should_retrain(report):
        print("[INFO] Drift detected → retraining model")
        subprocess.run(["python", "-m", "src.model.retrain"])
    else:
        print("[INFO] No drift → skip retraining")

if __name__ == "__main__":
    main()
