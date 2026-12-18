"""Serving: FastAPI, който винаги сервира текущия champion от Model Registry.

Защо не просто `mlflow models serve`? Защото моделът иска ПРИЗНАЦИ (лагове, плъзгащи средни),
а клиентът има само СУРОВИ дневни данни. Тук превръщаме суровата история в признаци със
същия код като при обучението (features.make_features) → няма training/serving skew.

След преобучение: POST /reload → зарежда новия champion без рестарт.
"""
from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from datetime import date

import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import load_params, setup_mlflow
from .features import CAT_FEATURES, MIN_HISTORY_DAYS, feature_columns, make_features
from .ingest import DAILY_VARS
from .registry import CHAMPION, get_alias, load_alias
from .train import predict

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


class DayObs(BaseModel):
    date: date
    tmax: float
    tmin: float
    tmean: float
    precip: float = Field(ge=0)
    wind_max: float = Field(ge=0)
    wind_dir: float = Field(ge=0, le=360)
    radiation: float = Field(ge=0)
    rh_mean: float = Field(ge=0, le=100)
    pressure: float
    cloud: float = Field(ge=0, le=100)


class PredictRequest(BaseModel):
    city: str
    history: list[DayObs] = Field(min_length=MIN_HISTORY_DAYS, description="поне 8 последователни дни, последният = днес")


class ModelRegistryCache:
    def __init__(self, params: dict):
        self.params, self.models, self.lock = params, {}, threading.Lock()

    def reload(self) -> dict:
        loaded = {}
        for t, task in self.params["tasks"].items():
            mv = get_alias(task["registered_model"], CHAMPION)
            if mv is not None:
                loaded[t] = {"model": load_alias(task["registered_model"]), "version": mv.version,
                             "train_end": mv.tags.get("train_end"), "task": task}
        with self.lock:
            self.models = loaded
        return self.versions()

    def versions(self) -> dict:
        return {t: {"version": m["version"], "train_end": m["train_end"]} for t, m in self.models.items()}


def create_app(params: dict | None = None) -> FastAPI:
    params = params or load_params()
    setup_mlflow(params)
    cache = ModelRegistryCache(params)

    @asynccontextmanager
    async def lifespan(_app):
        cache.reload()  # при старт зарежда champion-ите от registry
        yield

    app = FastAPI(title="Weather BG — MLflow champion serving", version="0.1.0", lifespan=lifespan)
    app.state.cache = cache

    def _predict(city: str, hist: pd.DataFrame) -> dict:
        if not cache.models:
            raise HTTPException(503, "няма champion модел — пусни pipeline-а първо")
        hist = hist.sort_values("date").assign(city=city, date=lambda d: pd.to_datetime(d.date))
        if hist.date.diff().dropna().dt.days.ne(1).any():
            raise HTTPException(422, "историята трябва да е от последователни дни без дупки")
        feats = make_features(hist, params["features"]["rain_mm"])
        num = feature_columns(feats)
        row = feats.iloc[[-1]]
        if row[num].isna().any(axis=None):
            raise HTTPException(422, f"недостатъчна история (нужни ≥{MIN_HISTORY_DAYS} дни)")
        out = {"city": city, "for_date": str((row.date.iloc[0] + pd.Timedelta(days=1)).date())}
        with cache.lock:
            for t, m in cache.models.items():
                val = float(predict(m["model"], m["task"], row[num + CAT_FEATURES])[0])
                out[t] = {"value": round(val, 3), "model_version": m["version"]}
        if "rain" in out:
            out["rain"]["will_rain"] = out["rain"]["value"] >= 0.5
        if city not in params["data"]["cities"]:
            out["warning"] = f"градът не е в обучаващите данни: {list(params['data']['cities'])}"
        return out

    @app.get("/health")
    def health():
        if not cache.models:
            raise HTTPException(503, "няма зареден модел")
        return {"status": "ok", "models": cache.versions()}

    @app.get("/models")
    def models():
        return cache.versions()

    @app.post("/reload")
    def reload():
        return {"reloaded": cache.reload()}

    @app.post("/predict")
    def predict_endpoint(req: PredictRequest):
        hist = pd.DataFrame([d.model_dump() for d in req.history])
        return _predict(req.city, hist)

    @app.get("/forecast/{city}")
    def forecast(city: str):
        """Тегли последните 10 дни от Open-Meteo и прогнозира утре (нужен е интернет)."""
        if city not in params["data"]["cities"]:
            raise HTTPException(404, f"непознат град; опции: {list(params['data']['cities'])}")
        lat, lon = params["data"]["cities"][city]
        try:
            r = requests.get(FORECAST_URL, timeout=30, params=dict(
                latitude=lat, longitude=lon, daily=",".join(DAILY_VARS), past_days=10, forecast_days=1,
                timezone="Europe/Sofia"))
            r.raise_for_status()
        except requests.RequestException as e:
            raise HTTPException(502, f"Open-Meteo недостъпен: {e}") from e
        hist = pd.DataFrame(r.json()["daily"]).rename(columns={"time": "date", **DAILY_VARS})
        hist = hist[pd.to_datetime(hist.date) <= pd.Timestamp(date.today())].dropna()
        return _predict(city, hist)

    return app


