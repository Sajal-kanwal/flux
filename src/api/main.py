"""
LOB-Transformer FastAPI Inference Server
=========================================
High-concurrency prediction server for real-time LOB analysis.

Endpoints:
    GET  /                     — Health check
    GET  /status               — Model and buffer status
    POST /predict              — Single tick prediction
    POST /predict/batch        — Batch prediction (multiple ticks)
    GET  /stream               — Server-Sent Events live prediction stream
    POST /reset                — Reset rolling buffer
    GET  /metrics              — Prometheus-style metrics

Run with:
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
"""
import asyncio
import json
import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field

# ── Bootstrap path so src/ imports work ──────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.predictor import LOBPredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Global state
# ─────────────────────────────────────────────────────────────────────────────
predictor: LOBPredictor | None = None
prediction_history: deque = deque(maxlen=500)   # Last 500 predictions for /stream
metrics_store = {
    "total_predictions": 0,
    "total_latency_ms": 0.0,
    "up_count": 0,
    "down_count": 0,
    "flat_count": 0,
    "start_time": time.time(),
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown."""
    global predictor
    logger.info("🚀 Starting LOB-Transformer Inference Server...")
    predictor = LOBPredictor(
        checkpoint_path="checkpoints/power_model_best.pt",
        sequence_length=100,
        input_dim=92,
    )
    logger.info("✅ Model loaded. Server ready.")
    yield
    logger.info("👋 Shutting down server.")


# ─────────────────────────────────────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="LOB-Transformer Inference API",
    description="Real-time market microstructure prediction via Variable Selection Transformer",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],    # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Request / Response schemas
# ─────────────────────────────────────────────────────────────────────────────
class TickRequest(BaseModel):
    """A single LOB feature vector for one 100ms snapshot."""
    features: list[float] = Field(
        ...,
        description="Feature vector of length matching model input_dim (93 for Transformer, 40 for DeepLOB)",
        min_length=1,
    )
    timestamp_ms: int | None = Field(
        default=None,
        description="Unix timestamp in milliseconds (optional, defaults to server time)",
    )
    symbol: str = Field(default="BTCUSDT", description="Trading pair symbol")


class BatchTickRequest(BaseModel):
    """Multiple ticks sent at once — each gets a prediction."""
    ticks: list[TickRequest] = Field(..., min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    direction: str
    confidence: float
    probabilities: dict[str, float]
    return_forecast_pct: float
    buffer_fill_pct: float
    buffer_ready: bool
    ticks_received: int
    latency_ms: float
    timestamp_ms: int
    symbol: str
    quantiles_pct: dict[str, float] | None = None
    is_actionable: bool | None = None
    top_feature_indices: list[int] | None = None


# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────
def _record_prediction(result: dict, latency_ms: float, symbol: str):
    """Update metrics store and history."""
    metrics_store["total_predictions"] += 1
    metrics_store["total_latency_ms"] += latency_ms
    direction = result["direction"]
    if direction == "UP":
        metrics_store["up_count"] += 1
    elif direction == "DOWN":
        metrics_store["down_count"] += 1
    else:
        metrics_store["flat_count"] += 1

    entry = {**result, "latency_ms": round(latency_ms, 3), "symbol": symbol,
             "timestamp_ms": int(time.time() * 1000)}
    prediction_history.append(entry)
    return entry


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
async def root():
    return {
        "service": "LOB-Transformer Inference API",
        "version": "1.0.0",
        "status": "running",
        "model": "transformer_full (VSN + Multi-Task)",
    }


@app.get("/status", tags=["Health"])
async def status():
    """Model and buffer warm-up status."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return predictor.get_status()


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict(req: TickRequest):
    """
    Push one LOB feature vector into the rolling buffer and get an
    immediate directional prediction.

    The model predicts the mid-price movement **10 seconds ahead** (k=100 steps).
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    t_start = time.perf_counter()
    result = predictor.push_tick(req.features)
    latency_ms = (time.perf_counter() - t_start) * 1000

    entry = _record_prediction(result, latency_ms, req.symbol)
    return JSONResponse(content=entry)


@app.post("/predict/batch", tags=["Inference"])
async def predict_batch(req: BatchTickRequest):
    """
    Push multiple ticks sequentially, getting a prediction for each.
    Useful for replaying historical data or testing the buffer warmup.
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    responses = []
    for tick in req.ticks:
        t_start = time.perf_counter()
        result = predictor.push_tick(tick.features)
        latency_ms = (time.perf_counter() - t_start) * 1000
        entry = _record_prediction(result, latency_ms, tick.symbol)
        responses.append(entry)

    return {"predictions": responses, "count": len(responses)}


@app.get("/stream", tags=["Streaming"])
async def stream_predictions(request: Request):
    """
    Server-Sent Events (SSE) stream of live predictions.
    The Next.js dashboard connects here to receive real-time signals.

    Connect with:
        const es = new EventSource('http://localhost:8000/stream');
        es.onmessage = (e) => console.log(JSON.parse(e.data));
    """
    async def event_generator() -> AsyncGenerator[str, None]:
        last_sent_idx = len(prediction_history)
        yield f"data: {json.dumps({'type': 'connected', 'msg': 'LOB-Transformer stream active'})}\n\n"

        while True:
            if await request.is_disconnected():
                break

            current_len = len(prediction_history)
            if current_len > last_sent_idx:
                # Send all new predictions since last check
                new_preds = list(prediction_history)[last_sent_idx:]
                for pred in new_preds:
                    yield f"data: {json.dumps(pred)}\n\n"
                last_sent_idx = current_len
            else:
                # Send keepalive heartbeat every 2s
                heartbeat = {
                    "type": "heartbeat",
                    "ts": int(time.time() * 1000),
                    "total_predictions": metrics_store["total_predictions"],
                }
                yield f"data: {json.dumps(heartbeat)}\n\n"

            await asyncio.sleep(0.1)  # 100ms poll — matches LOB snapshot interval

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.post("/reset", tags=["Control"])
async def reset_buffer():
    """Reset the rolling feature buffer (e.g., at session start)."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    predictor.reset_buffer()
    return {"status": "ok", "message": "Buffer cleared. Warming up..."}


@app.get("/metrics", tags=["Observability"])
async def get_metrics():
    """Prometheus-style observability metrics."""
    n = metrics_store["total_predictions"]
    uptime_s = time.time() - metrics_store["start_time"]
    avg_latency = metrics_store["total_latency_ms"] / n if n > 0 else 0

    return {
        "uptime_seconds": round(uptime_s, 1),
        "total_predictions": n,
        "predictions_per_second": round(n / uptime_s, 2) if uptime_s > 0 else 0,
        "avg_latency_ms": round(avg_latency, 3),
        "direction_counts": {
            "UP":   metrics_store["up_count"],
            "FLAT": metrics_store["flat_count"],
            "DOWN": metrics_store["down_count"],
        },
        "direction_pct": {
            "UP":   round(metrics_store["up_count"] / n * 100, 1) if n > 0 else 0,
            "FLAT": round(metrics_store["flat_count"] / n * 100, 1) if n > 0 else 0,
            "DOWN": round(metrics_store["down_count"] / n * 100, 1) if n > 0 else 0,
        },
        "model_status": predictor.get_status() if predictor else "not_loaded",
    }


@app.get("/history", tags=["Observability"])
async def prediction_history_endpoint(limit: int = 50):
    """Return the last N predictions."""
    history = list(prediction_history)
    return {
        "predictions": history[-limit:],
        "total_available": len(history),
    }
