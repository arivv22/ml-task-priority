from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
from pathlib import Path
from src.features.build_features import build_features
from src.monitoring.logging import log_requests
from fastapi import Request
from fastapi.responses import JSONResponse
import logging
from src.monitoring.prediction_log import log_prediction
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response


app = FastAPI(title="Task Priority API")
app.middleware("http")(log_requests)

MODEL_PATH = Path(__file__).resolve().parents[2] / "model.joblib"
model = joblib.load(MODEL_PATH)


class TaskInput(BaseModel):
    estimated_minutes: float = Field(gt=0, le=240)
    days_until_deadline: int = Field(ge=-30, le=365)
    past_delay_ratio: float = Field(ge=0.0, le=1.0)
    tasks_in_backlog: int = Field(ge=0, le=100)
    day_of_week: int = Field(ge=0, le=6)

logger = logging.getLogger(__name__)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(task: TaskInput):
    df = pd.DataFrame([task.model_dump()])
    X = build_features(df)
    pred = model.predict(X)[0]

    log_prediction(task.model_dump(), int(pred))

    return {"priority": int(pred)}

@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )
