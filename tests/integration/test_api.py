import os
import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
import os
os.environ["MODEL_PATH"] = "models_test/test_model.pkl"

from src.main import app




@pytest.fixture(scope="module")
def client():
    os.makedirs("models_test", exist_ok=True)
    model_path = "models_test/test_model.pkl"

    iris = load_iris()
    model = LogisticRegression(max_iter=200)
    model.fit(iris.data, iris.target)
    joblib.dump(model, model_path)

    os.environ["MODEL_PATH"] = model_path

    with TestClient(app) as test_client:
        yield test_client

    os.remove(model_path)
    os.rmdir("models_test")
    del os.environ["MODEL_PATH"]


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_predict_valid_input(client):
    payload = {"data": [[5.1, 3.5, 1.4, 0.2]]}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert "predictions" in response.json()


def test_predict_invalid_format(client):
    response = client.post("/predict", json={"data": "invalid"})
    assert response.status_code == 422


def test_predict_missing_field(client):
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_predict_empty_list(client):
    response = client.post("/predict", json={"data": []})
    assert response.status_code == 200
    assert response.json() == {"predictions": []}
