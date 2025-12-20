from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
from pathlib import Path
from src.features.build_features import build_features

app = FastAPI(title="Task Priority API")

MODEL_PATH = Path(__file__).resolve().parents[2] / "model.joblib"
model = joblib.load(MODEL_PATH)


class TaskInput(BaseModel):
    estimated_minutes: float = Field(gt=0, le=240)
    days_until_deadline: int = Field(ge=-30, le=365)
    past_delay_ratio: float = Field(ge=0.0, le=1.0)
    tasks_in_backlog: int = Field(ge=0, le=100)
    day_of_week: int = Field(ge=0, le=6)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(task: TaskInput):
    try:
        df = pd.DataFrame([task.model_dump()])
        X = build_features(df)
        pred = model.predict(X)[0]
        return {"priority": int(pred)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
