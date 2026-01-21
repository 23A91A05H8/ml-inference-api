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


def test_prediction_success(temp_model_file):
    model = MLModel(temp_model_file)
    data = [[1.0, 2.0, 3.0, 4.0]]
    preds = model.predict(data)
    assert preds == [0]


def test_prediction_without_model(temp_model_file):
    model = MLModel(temp_model_file)
    model._model = None
    with pytest.raises(RuntimeError):
        model.predict([[1, 2, 3, 4]])



def test_prediction_invalid_input(temp_model_file):
    model = MLModel(temp_model_file)
    with pytest.raises(ValueError):
        model.predict([["a", "b", "c", "d"]])
