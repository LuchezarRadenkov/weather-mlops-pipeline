import json

import mlflow
import pytest

from weather_mlops import registry
from weather_mlops.pipeline import run
from weather_mlops.train import is_better, passes_gate


def test_promotion_rules():
    hi = {"greater_is_better": True, "quality_gate": 0.7}
    lo = {"greater_is_better": False, "quality_gate": 3.0}
    assert is_better(hi, 0.80, 0.79, 0.005) and not is_better(hi, 0.792, 0.79, 0.005)
    assert is_better(lo, 1.50, 1.60, 0.05) and not is_better(lo, 1.58, 1.60, 0.05)
    assert passes_gate(hi, 0.71) and not passes_gate(hi, 0.69)
    assert passes_gate(lo, 2.9) and not passes_gate(lo, 3.1)


def test_full_lifecycle(params):
    # 1) първо пускане → няма champion → обучава и промотира
    r1 = run(params)
    assert r1["retrained"]
    st = registry.status(params)
    for t in params["tasks"]:
        assert st[t]["champion"]["version"] == 1, st
        assert st[t]["champion"]["data_source"] == "synthetic"

    # MLflow има params, metrics, artifacts
    client = mlflow.MlflowClient()
    mv = client.get_model_version_by_alias("weather-rain", "champion")
    run_data = client.get_run(mv.run_id).data
    assert "test_roc_auc" in run_data.metrics and "baseline_climatology_roc_auc" in run_data.metrics
    assert run_data.params["data_source"] == "synthetic" and "data_hash" in run_data.params
    arts = {a.path for a in client.list_artifacts(mv.run_id)}
    assert {"reference", "plots", "metrics.json", "promotion_decision.json"} <= arts

    # 2) същите данни → няма drift → не обучава
    r2 = run(params, skip_ingest=True)
    assert not r2["retrained"], r2["decision"]

    # 3) --force с идентични данни → нова версия, но НЕ се промотира (не е по-добра)
    r3 = run(params, skip_ingest=True, force=True)
    assert r3["results"]["rain"]["challenger_version"] == "2"
    assert not r3["results"]["rain"]["promoted"]
    assert registry.status(params)["rain"]["champion"]["version"] == 1
    assert registry.status(params)["rain"]["challenger"]["version"] == 2

    # 4) затопляне → drift → преобучение
    params["data"]["synthetic"] = {"warming": 5.0, "drift_from": "2026-06-01"}
    r4 = run(params)
    assert r4["retrained"]
    assert any("drift" in r or "performance" in r for r in r4["decision"]["reasons"]), r4["decision"]
    rep = json.load(open("reports/drift_report.json", encoding="utf-8"))
    assert "tmean" in rep["data_drift"]["drifted_features"]


def test_rollback(params):
    run(params)
    with pytest.raises(RuntimeError):
        registry.rollback(params, "rain")      # няма предишен champion
    # ръчно промотираме нова версия с force, после връщаме назад
    params["data"]["synthetic"] = {"warming": 5.0, "drift_from": "2026-06-01"}
    from weather_mlops import pipeline
    res = pipeline.run(params, force=True, tasks=["rain"])
    if not res["results"]["rain"]["promoted"]:
        mlflow.MlflowClient().set_registered_model_alias("weather-rain", "previous-champion", "1")
        mlflow.MlflowClient().set_registered_model_alias("weather-rain", "champion", "2")
    registry.rollback(params, "rain")
    st = registry.status(params)["rain"]
    assert st["champion"]["version"] == 1 and st["previous-champion"]["version"] == 2


def test_bad_data_stops_pipeline(params, monkeypatch):
    from weather_mlops import ingest
    from weather_mlops.validate import DataValidationError
    orig = ingest.make_synthetic
    monkeypatch.setattr(ingest, "make_synthetic", lambda *a, **k: orig(*a, **k).assign(pressure=-1))
    with pytest.raises(DataValidationError):
        run(params)
    assert registry.get_alias("weather-rain", "champion") is None   # нищо не е регистрирано
