import pytest

from app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.testing = True
    return app.test_client()


def test_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.get_json() == {"status": "ok"}


def test_analyze_requires_title(client):
    resp = client.post("/api/analyze", json={"title": ""})
    assert resp.status_code == 400


def test_analyze_rejects_non_object_json_body(client):
    resp = client.post("/api/analyze", json=["not", "an", "object"])
    assert resp.status_code == 400
    assert resp.get_json() == {"error": "title is required"}


def test_analyze_without_trained_model_returns_503(client, monkeypatch):
    from app import routes

    def fake_predict(title, author=""):
        raise routes.ModelNotTrainedError("Missing model artifacts")

    monkeypatch.setattr(routes, "predict", fake_predict)
    resp = client.post("/api/analyze", json={"title": "Some headline"})
    assert resp.status_code == 503
    assert "error" in resp.get_json()


def test_analyze_returns_trained_prediction(client, monkeypatch):
    from app import routes
    from app.inference import Prediction

    def fake_predict(title, author=""):
        return Prediction(
            verdict="Likely Fake",
            confidence=91.2,
            lr_score=88.0,
            nb_score=94.4,
            reason="stubbed reason",
        )

    monkeypatch.setattr(routes, "predict", fake_predict)
    resp = client.post("/api/analyze", json={"title": "Some headline"})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["verdict"] == "Likely Fake"
    assert body["lrScore"] == 88.0
    assert body["nbScore"] == 94.4
