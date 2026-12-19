"""Part E: Production FastAPI Service for ETA, Cancellation Risk, and Guardrailed RAG Support."""

import json
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from scripts.partD_rag_guardrails import answer_support_query

app = FastAPI(title="Food Delivery ML & GenAI Platform", version="1.0.0")

# Load production artefacts at startup
eta_pipe = joblib.load("models/eta_pipeline.joblib")
cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
with open("models/cancel_threshold.json", "r", encoding="utf-8") as f:
    cancel_meta = json.load(f)
CANCEL_THR = float(cancel_meta["threshold"])
rag_index = joblib.load("chroma_store/hybrid_index.joblib")


class OrderRequest(BaseModel):
    order_id: int = 99999
    order_ts: str = "2026-12-19 20:00:00"
    customer_id: int = 1001
    restaurant_id: int = 101
    city: str = "Bengaluru"
    order_value_inr: float = Field(450.0, gt=0)
    items: int = Field(3, ge=1)
    distance_km: float = Field(4.5, ge=0.1)
    prep_time_min: float = Field(18.0, ge=1.0)
    rider_load: float = Field(2.0, ge=0.0)
    weather: str = "Clear"
    traffic: str = "Medium"
    order_hour: int = Field(20, ge=0, le=23)
    day_of_week: int = Field(5, ge=0, le=6)
    is_weekend: int = Field(1, ge=0, le=1)
    promo_used: int = Field(0, ge=0, le=1)
    payment_mode: str = "UPI"
    customer_rating: float = Field(4.3, ge=1.0, le=5.0)
    restaurant_rating: float = Field(4.2, ge=1.0, le=5.0)


class SupportRequest(BaseModel):
    query: str


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "models_loaded": ["eta_pipeline", "cancel_pipeline", "hybrid_rag_index"],
        "cancel_threshold": CANCEL_THR,
    }


@app.post("/predict/eta")
def predict_eta(req: OrderRequest) -> dict:
    df = pd.DataFrame([req.model_dump()])
    pred_min = float(eta_pipe.predict(df)[0])
    return {"order_id": req.order_id, "predicted_eta_min": round(pred_min, 2)}


@app.post("/predict/cancel")
def predict_cancel(req: OrderRequest) -> dict:
    df = pd.DataFrame([req.model_dump()])
    prob = float(cancel_pipe.predict_proba(df)[0, 1])
    risk_flag = bool(prob >= CANCEL_THR)
    return {
        "order_id": req.order_id,
        "cancel_probability": round(prob, 4),
        "threshold": CANCEL_THR,
        "high_risk": risk_flag,
    }


@app.post("/support/ask")
def support_ask(req: SupportRequest) -> dict:
    return answer_support_query(req.query, rag_index)
