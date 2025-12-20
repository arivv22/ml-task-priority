import json
from datetime import datetime

LOG_FILE = "logs/predictions.jsonl"


def log_prediction(input_data: dict, prediction: int):
    record = {
        "timestamp": datetime.utcnow().isoformat(),
        "input": input_data,
        "prediction": prediction
    }

    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")
