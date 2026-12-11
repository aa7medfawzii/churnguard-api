"""ChurnGuard API: predicts churn probability, risk level and retention tips."""

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException

from app.logic import FEATURE_COLUMNS, clean_customers, explain, risk_level
from app.schemas import Customer, Prediction

log = logging.getLogger("churnguard")
logging.basicConfig(level=logging.INFO)

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
state = {"pipeline": None, "info": None, "error": None}


def load_model() -> None:
    """Load the saved pipeline once, when the server starts."""
    try:
        info = json.loads((MODEL_DIR / "model_info.json").read_text())
        if info["sklearn_version"] != sklearn.__version__:
            raise RuntimeError(
                f"Model was trained with scikit-learn {info['sklearn_version']} "
                f"but {sklearn.__version__} is installed. Retrain with train.py."
            )
        state["pipeline"] = joblib.load(MODEL_DIR / "churn_pipeline.joblib")
        state["info"] = info
        log.info("Model loaded: %s", info["model_version"])
    except Exception as exc:  # keep the server up so /health can explain what is wrong
        state["error"] = str(exc)
        log.error("Could not load model: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="ChurnGuard API",
    description="Customer churn probability, risk level and retention recommendations.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {"service": "ChurnGuard API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    loaded = state["pipeline"] is not None
    return {
        "status": "ok" if loaded else "model_not_loaded",
        "model_loaded": loaded,
        "model_version": state["info"]["model_version"] if loaded else None,
        "error": state["error"],
    }


@app.get("/model/info")
def model_info():
    if state["info"] is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return state["info"]


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    if state["pipeline"] is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    # 1. Clean exactly like in training.
    data = clean_customers(pd.DataFrame([customer.model_dump()]))

    # 2. Probability of churn from the saved pipeline.
    probability = float(state["pipeline"].predict_proba(data[FEATURE_COLUMNS])[0, 1])

    # 3. Risk level + recommendations.
    level = risk_level(probability)
    factors, recommendations = explain(data.iloc[0].to_dict(), level)

    return Prediction(
        customerID=customer.customerID,
        churn_probability=round(probability, 4),
        risk_level=level,
        risk_factors=factors,
        recommendations=recommendations,
        model_version=state["info"]["model_version"],
    )
