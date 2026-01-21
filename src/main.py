import os
import logging
from fastapi import FastAPI, HTTPException, status
from src.schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthCheckResponse,
)
from src.model import MLModel

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Environment variables
MODEL_PATH = os.getenv("MODEL_PATH", "/app/models/my_model.pkl")
PORT = int(os.getenv("PORT", "8000"))

# FastAPI app
app = FastAPI(
    title="ML Inference API",
    description="Production-ready FastAPI service for ML predictions",
    version="1.0.0",
)

ml_model = None


@app.on_event("startup")
async def load_model():
    global ml_model
    try:
        ml_model = MLModel(MODEL_PATH)
        logger.info("ML model loaded successfully on startup")
    except Exception:
        logger.exception("Failed to load ML model on startup")
        ml_model = None


@app.get(
    "/health",
    response_model=HealthCheckResponse,
    status_code=status.HTTP_200_OK,
)
async def health_check():
    logger.info("Health check endpoint called")
    return {"status": "healthy"}


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
)
async def predict(request: PredictionRequest):
    if ml_model is None:
        logger.error("Prediction requested but model not load
