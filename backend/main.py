"""Wine cultivar classifier API.

Every response includes which pod, pod IP and node handled the request, so the
frontend can show Kubernetes load balancing across backend replicas.
"""
import json
import os
import random
import socket
import time
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

MODEL_DIR = Path(__file__).parent / "model"
model = joblib.load(MODEL_DIR / "model.joblib")
metadata = json.loads((MODEL_DIR / "metadata.json").read_text())
N_FEATURES = len(metadata["features"])
CLASSES = metadata["classes"]

# Injected by the Kubernetes Downward API (see kubernetes/deployment.yaml).
POD_NAME = os.getenv("POD_NAME", socket.gethostname())
POD_IP = os.getenv("POD_IP", "unknown")
NODE_NAME = os.getenv("NODE_NAME", "unknown")

requests_served = 0

app = FastAPI(title="Wine Cultivar Classifier API", version="1.0.0")


def pod_info() -> dict:
    return {
        "pod": POD_NAME,
        "pod_ip": POD_IP,
        "node": NODE_NAME,
        "requests_served": requests_served,
    }


class PredictRequest(BaseModel):
    features: List[float] = Field(
        ...,
        min_length=N_FEATURES,
        max_length=N_FEATURES,
        description="Feature values in the order returned by GET /info",
    )


@app.get("/health")
def health():
    """Used by the readiness, liveness and startup probes."""
    return {"status": "ok"}


@app.get("/whoami")
def whoami():
    """Lightweight endpoint for the load-balancing test."""
    global requests_served
    requests_served += 1
    return pod_info()


@app.get("/info")
def info():
    """Model metadata the frontend uses to build its form and charts."""
    return {
        "dataset": metadata["dataset"],
        "model": metadata["model"],
        "test_accuracy": metadata["test_accuracy"],
        "n_train": metadata["n_train"],
        "n_test": metadata["n_test"],
        "classes": CLASSES,
        "features": metadata["features"],
        "served_by": pod_info(),
    }


@app.get("/sample")
def sample(cultivar: Optional[int] = Query(None, ge=0, le=len(CLASSES) - 1)):
    """Return a random held-out wine sample, optionally from one cultivar."""
    pool = metadata["test_samples"]
    if cultivar is not None:
        pool = [s for s in pool if s["label"] == cultivar]
    chosen = random.choice(pool)
    return {
        "features": chosen["features"],
        "label": chosen["label"],
        "cultivar": CLASSES[chosen["label"]],
    }


@app.post("/predict")
def predict(request: PredictRequest):
    global requests_served
    started = time.perf_counter()

    x = np.asarray([request.features], dtype=float)
    if not np.all(np.isfinite(x)):
        raise HTTPException(status_code=422, detail="All features must be finite numbers.")

    probabilities = model.predict_proba(x)[0]
    class_id = int(np.argmax(probabilities))
    requests_served += 1

    return {
        "class_id": class_id,
        "cultivar": CLASSES[class_id],
        "confidence": round(float(probabilities[class_id]), 4),
        "probabilities": {
            name: round(float(p), 4) for name, p in zip(CLASSES, probabilities)
        },
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        "served_by": pod_info(),
    }
