import os
from contextlib import asynccontextmanager
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field


MODEL_PATH = os.getenv(
    "MODEL_PATH",
    os.path.join(os.path.dirname(__file__), "models", "random_forest.pkl"),
)


class HouseFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bedrooms: int = Field(..., ge=0)
    bathrooms: float = Field(..., ge=0)
    sqft_living: float = Field(..., gt=0)
    sqft_lot: float = Field(..., gt=0)
    floors: float = Field(..., gt=0)
    waterfront: int = Field(..., ge=0, le=1)
    view: int = Field(..., ge=0)
    condition: int = Field(..., ge=1)
    yr_built: int = Field(..., ge=1600)
    yr_renovated: int = Field(..., ge=0)
    city: str = Field(..., min_length=1)
    statezip: str = Field(..., min_length=1)


class PredictionResponse(BaseModel):
    predicted_price: float
    model_path: str


def load_model(path: str) -> Any:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model not found at {path}")
    return joblib.load(path)


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.model = None
    application.state.model_error = None

    try:
        application.state.model = load_model(MODEL_PATH)
    except Exception as exc:
        application.state.model_error = str(exc)

    yield


app = FastAPI(
    title="House Price Prediction API",
    description="Predict house prices with the trained scikit-learn pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {
        "name": "House Price Prediction API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health(request: Request):
    model = getattr(request.app.state, "model", None)
    return {
        "status": "healthy" if model is not None else "degraded",
        "model_loaded": model is not None,
        "model_path": MODEL_PATH,
    }


@app.get("/ready")
def readiness(request: Request):
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=getattr(request.app.state, "model_error", "Model is not loaded"),
        )
    return {"status": "ready"}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures, request: Request):
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=getattr(request.app.state, "model_error", "Model is not loaded"),
        )

    frame = pd.DataFrame([features.model_dump()])

    try:
        prediction = model.predict(frame)[0]
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Prediction failed: {exc}",
        ) from exc

    return PredictionResponse(
        predicted_price=float(prediction),
        model_path=MODEL_PATH,
    )
