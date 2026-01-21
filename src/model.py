import os
import joblib
import logging
import numpy as np
from typing import List, Union

logger = logging.getLogger(__name__)


class MLModel:
    _instance = None
    _model = None
    _model_path = None

    def __new__(cls, model_path: str):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model_path = model_path
            cls._instance._load_model()
        elif cls._instance._model_path != model_path:
            logger.info("Model path changed. Reloading model.")
            cls._instance._model_path = model_path
            cls._instance._load_model()
        return cls._instance

    def _load_model(self):
        if not os.path.exists(self._model_path):
            logger.error(f"Model file not found at {self._model_path}")
            raise FileNotFoundError(f"Model file not found at {self._model_path}")

        try:
            self._model = joblib.load(self._model_path)
            logger.info(f"Model loaded successfully from {self._model_path}")
        except Exception as e:
            logger.exception("Failed to load model")
            raise RuntimeError("Failed to load ML model") from e

    def predict(self, data: List[List[Union[float, int]]]):
        if self._model is None:
            logger.error("Prediction requested but model is not loaded")
            raise RuntimeError("Model not loaded")

        try:
            np_data = np.array(data, dtype=float)
            predictions = self._model.predict(np_data)
            return predictions.tolist()
        except Exception as e:
            logger.exception("Prediction failed")
            raise ValueError("Prediction failed") from e
