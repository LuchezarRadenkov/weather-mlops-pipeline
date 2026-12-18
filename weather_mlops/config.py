"""Зареждане на params.yaml и настройка на MLflow."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PARAMS = ROOT / "params.yaml"


def load_params(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path or os.environ.get("WEATHER_PARAMS", DEFAULT_PARAMS))
    with open(path, encoding="utf-8") as f:
        params = yaml.safe_load(f)
    params["_path"] = str(path)
    return params


def setup_mlflow(params: dict[str, Any]) -> str:
    """Env MLFLOW_TRACKING_URI има предимство (напр. отдалечен сървър в CI)."""
    import mlflow

    uri = os.environ.get("MLFLOW_TRACKING_URI") or params["mlflow"]["tracking_uri"]
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(params["mlflow"]["experiment"])
    return uri


def params_hash(params: dict[str, Any]) -> str:
    clean = {k: v for k, v in params.items() if not k.startswith("_")}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, default=str).encode()).hexdigest()[:12]


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]
