from fastapi.testclient import TestClient

import app as app_module


class DummyModel:
    def predict(self, frame):
        assert list(frame.columns) == [
            "bedrooms",
            "bathrooms",
            "sqft_living",
            "sqft_lot",
            "floors",
            "waterfront",
            "view",
            "condition",
            "yr_built",
            "yr_renovated",
            "city",
            "statezip",
        ]
        return [425000.0]


VALID_HOUSE = {
    "bedrooms": 3,
    "bathrooms": 2,
    "sqft_living": 1800,
    "sqft_lot": 5000,
    "floors": 1,
    "waterfront": 0,
    "view": 0,
    "condition": 3,
    "yr_built": 1995,
    "yr_renovated": 0,
    "city": "Seattle",
    "statezip": "WA 98101",
}


def test_predict(monkeypatch):
    monkeypatch.setattr(app_module, "load_model", lambda path: DummyModel())

    with TestClient(app_module.app) as client:
        response = client.post("/predict", json=VALID_HOUSE)

    assert response.status_code == 200
    assert response.json()["predicted_price"] == 425000.0


def test_health_reports_loaded_model(monkeypatch):
    monkeypatch.setattr(app_module, "load_model", lambda path: DummyModel())

    with TestClient(app_module.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True
    assert response.json()["status"] == "healthy"


def test_missing_model_returns_degraded_health(monkeypatch):
    monkeypatch.setattr(
        app_module,
        "load_model",
        lambda path: (_ for _ in ()).throw(FileNotFoundError("missing model")),
    )

    with TestClient(app_module.app) as client:
        health = client.get("/health")
        ready = client.get("/ready")

    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert ready.status_code == 503


def test_invalid_input_is_rejected():
    with TestClient(app_module.app) as client:
        response = client.post(
            "/predict",
            json={**VALID_HOUSE, "sqft_living": -1},
        )

    assert response.status_code == 422
