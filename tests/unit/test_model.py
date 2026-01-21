import os
import joblib
import pytest
import numpy as np
from src.model import MLModel


class DummyModel:
    def predict(self, data):
        return np.zeros(len(data), dtype=int)


@pytest.fixture
def temp_model_file(tmp_path):
    model_path = tmp_path / "dummy_model.pkl"
    joblib.dump(DummyModel(), model_path)
    return str(model_path)


def test_model_load_success(temp_model_file):
    model = MLModel(temp_model_file)
    assert model._model is not None


def test_model_file_not_found():
    with pytest.raises(FileNotFoundError):
        MLModel("non_existent_model.pkl")


def test_prediction_success(temp_model_
