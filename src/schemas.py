from pydantic import BaseModel, Field
from typing import List, Union


class PredictionRequest(BaseModel):
    data: List[List[Union[float, int]]] = Field(
        ..., description="List of feature vectors for prediction"
    )


class PredictionResponse(BaseModel):
    predictions: List[Union[int, float]] = Field(
        ..., description="List of model predictions"
    )


class HealthCheckResponse(BaseModel):
    status: str = Field(
        "healthy", description="Status of the API service"
    )
