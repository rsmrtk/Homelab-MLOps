"""FastAPI inference server — loads the latest registered model from MLflow
and exposes it for prediction, with Prometheus metrics for monitoring."""
import os

import mlflow
import pandas as pd
from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel

MODEL_NAME = "iris-classifier"
MODEL_STAGE = os.environ.get("MODEL_STAGE", "Production")

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow.mlops.local"))

app = FastAPI(title="Iris Classifier Inference API")
Instrumentator().instrument(app).expose(app)

_model = None


def get_model():
    global _model
    if _model is None:
        _model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{MODEL_STAGE}")
    return _model


class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: IrisFeatures):
    df = pd.DataFrame([{
        "sepal length (cm)": features.sepal_length,
        "sepal width (cm)": features.sepal_width,
        "petal length (cm)": features.petal_length,
        "petal width (cm)": features.petal_width,
    }])
    prediction = get_model().predict(df)
    return {"prediction": int(prediction[0])}
