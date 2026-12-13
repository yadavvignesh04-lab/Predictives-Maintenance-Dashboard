"""FastAPI prediction service with simulated live sensor feed and webhook alerts."""
import os
import time
import random
import threading
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "models/failure_model.joblib")
ALERT_THRESHOLD = float(os.getenv("ALERT_THRESHOLD", "0.70"))
WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "")

app = FastAPI(title="Predictive Maintenance API", version="1.0.0")
latest = {"status": "starting", "timestamp": None}
history = []
model_bundle = None

class SensorReading(BaseModel):
    temperature: float = Field(..., ge=0, le=200)
    vibration: float = Field(..., ge=0, le=30)
    pressure: float = Field(..., ge=0, le=300)
    rpm: float = Field(..., ge=0, le=5000)
    current: float = Field(..., ge=0, le=100)

def predict(reading):
    global model_bundle
    if model_bundle is None:
        model_bundle = joblib.load(MODEL_PATH)
    features = model_bundle["features"]
    frame = pd.DataFrame([[getattr(reading, f) for f in features]], columns=features)
    probability = float(model_bundle["model"].predict_proba(frame)[0, 1])
    return probability

def send_alert(payload):
    if not WEBHOOK_URL:
        return "not_configured"
    try:
        response = requests.post(WEBHOOK_URL, json=payload, timeout=4)
        response.raise_for_status()
        return "sent"
    except requests.RequestException:
        return "failed"

def simulated_stream():
    global latest
    while True:
        reading = SensorReading(
            temperature=round(random.gauss(72, 15), 2),
            vibration=round(max(0.1, random.gauss(4.2, 2.2)), 2),
            pressure=round(random.gauss(100, 18), 2),
            rpm=round(random.gauss(1500, 250), 2),
            current=round(max(1, random.gauss(18, 6)), 2)
        )
        try:
            probability = predict(reading)
            alert = probability >= ALERT_THRESHOLD
            item = {
                **reading.model_dump(),
                "failure_probability": round(probability, 4),
                "alert": alert,
                "alert_status": send_alert({
                    "event": "predictive_maintenance_alert",
                    "failure_probability": round(probability, 4),
                    "threshold": ALERT_THRESHOLD,
                    "sensors": reading.model_dump(),
                    "timestamp": datetime.now(timezone.utc).isoformat()
                }) if alert else "not_required",
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            latest = item
            history.append(item)
            del history[:-300]
        except Exception as exc:
            latest = {"status": "error", "detail": str(exc)}
        time.sleep(2)

@app.on_event("startup")
def startup():
    global model_bundle
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError("Model file missing. Run train_model.py before starting the API.")
    model_bundle = joblib.load(MODEL_PATH)
    threading.Thread(target=simulated_stream, daemon=True).start()

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model_bundle is not None}

@app.get("/latest")
def get_latest():
    return latest

@app.get("/history")
def get_history():
    return history

@app.post("/predict")
def predict_endpoint(reading: SensorReading):
    probability = predict(reading)
    return {
        "failure_probability": round(probability, 4),
        "alert": probability >= ALERT_THRESHOLD,
        "threshold": ALERT_THRESHOLD
    }
