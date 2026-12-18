import pandas as pd
import pytest
from fastapi.testclient import TestClient

from weather_mlops.ingest import make_synthetic
from weather_mlops.pipeline import run
from weather_mlops.serve import create_app


def _history(params, days=10):
    d = params["data"]
    df = make_synthetic(d["cities"], "2026-11-01", "2026-11-30", seed=5)
    df = df[df.city == "Sofia"].tail(days).drop(columns="city")
    df["date"] = df.date.dt.strftime("%Y-%m-%d")
    return df.to_dict("records")


def test_no_model_returns_503(params):
    with TestClient(create_app(params)) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json={"city": "Sofia", "history": _history(params)}).status_code == 503


@pytest.fixture
def client(params):
    run(params, tasks=None)
    with TestClient(create_app(params)) as c:
        yield c


def test_health_and_predict(client, params):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["models"]["rain"]["version"] == 1
    r = client.post("/predict", json={"city": "Sofia", "history": _history(params)})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["for_date"] == "2026-12-01"
    assert 0 <= body["rain"]["value"] <= 1 and isinstance(body["rain"]["will_rain"], bool)
    assert -30 < body["tmax"]["value"] < 45


def test_predict_validation_errors(client, params):
    assert client.post("/predict", json={"city": "Sofia", "history": _history(params, 5)}).status_code == 422
    hist = _history(params)
    del hist[4]                                  # дупка в дните
    assert client.post("/predict", json={"city": "Sofia", "history": hist}).status_code == 422
    bad = _history(params)
    bad[0]["rh_mean"] = 150
    assert client.post("/predict", json={"city": "Sofia", "history": bad}).status_code == 422


def test_reload_picks_up_new_champion(client, params):
    import mlflow
    run(params, skip_ingest=True, force=True)    # v2 (не е промотиран автоматично)
    mlflow.MlflowClient().set_registered_model_alias("weather-rain", "champion", "2")
    assert client.get("/models").json()["rain"]["version"] == 1
    assert client.post("/reload").json()["reloaded"]["rain"]["version"] == 2
