import copy
import os

import pytest

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from weather_mlops.config import load_params  # noqa: E402
from weather_mlops.ingest import make_synthetic  # noqa: E402

BASE = load_params()


@pytest.fixture
def params(tmp_path, monkeypatch):
    """Малка, бърза конфигурация: 2 града, ~5 години синтетични данни, MLflow в tmp папка."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    p = copy.deepcopy(BASE)
    p["data"].update(source="synthetic", start="2021-01-01", end="2026-11-30",
                     path=str(tmp_path / "data" / "weather.csv"),
                     cities={"Sofia": [42.70, 23.32], "Varna": [43.21, 27.92]})
    p["mlflow"]["tracking_uri"] = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    p["mlflow"]["experiment"] = "test"
    for t in p["tasks"].values():
        t["params"]["max_iter"] = 60
    p["tasks"]["rain"]["quality_gate"] = 0.6
    p["drift"]["min_labeled_rows"] = 20
    p["_path"] = BASE["_path"]
    return p


@pytest.fixture
def raw(params):
    d = params["data"]
    return make_synthetic(d["cities"], d["start"], d["end"], seed=1)
