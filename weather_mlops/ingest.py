"""Стъпка 1: Ingest. Тегли дневни данни от Open-Meteo (ERA5 архив) или генерира синтетични.

Синтетичните данни имат реалистични сезони и „физика“ (ниско налягане + влажност → дъжд),
за да може моделът да научи нещо. Използват се в тестове и когато няма интернет.
"""
from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
CALLS_PER_MINUTE = 540      # безплатният лимит е 600/мин; оставяме малък запас
MAX_ATTEMPTS = 4
RETRY_WAIT_S = 65           # лимитът се нулира след минута
DAILY_VARS = {
    "temperature_2m_max": "tmax", "temperature_2m_min": "tmin", "temperature_2m_mean": "tmean",
    "precipitation_sum": "precip", "wind_speed_10m_max": "wind_max",
    "wind_direction_10m_dominant": "wind_dir", "shortwave_radiation_sum": "radiation",
    "relative_humidity_2m_mean": "rh_mean", "pressure_msl_mean": "pressure",
    "cloud_cover_mean": "cloud",
}
RAW_COLUMNS = ["date", "city", *DAILY_VARS.values()]


def resolve_dates(cfg: dict) -> tuple[str, str]:
    end = cfg.get("end") or (date.today() - timedelta(days=cfg.get("lag_days", 6))).isoformat()
    return cfg["start"], end


def _call_weight(start: str, end: str) -> float:
    """Колко „обаждания“ струва една заявка: Open-Meteo брои на всеки 2 седмици и на всеки 10 променливи."""
    days = (date.fromisoformat(end) - date.fromisoformat(start)).days + 1
    return max(1.0, days / 14) * max(1.0, len(DAILY_VARS) / 10)


def _get_with_retry(query: dict) -> dict:
    """GET с повторен опит при временни грешки (429, 5xx, прекъсната връзка)."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            r = requests.get(ARCHIVE_URL, timeout=120, params=query)
        except (requests.ConnectionError, requests.Timeout) as e:
            if attempt == MAX_ATTEMPTS:
                raise
            problem = type(e).__name__
        else:
            if r.ok:
                return r.json()
            problem = f"HTTP {r.status_code}: {r.text[:200]}"
            # при изчерпан часов/дневен лимит чакането от минута не помага
            long_limit = r.status_code == 429 and any(w in r.text.lower() for w in ("hourly", "daily"))
            temporary = r.status_code == 429 or r.status_code >= 500
            if attempt == MAX_ATTEMPTS or long_limit or not temporary:
                raise requests.HTTPError(f"Open-Meteo {problem}", response=r)
        print(f"Open-Meteo: {problem}. Опит {attempt}/{MAX_ATTEMPTS}, чакам {RETRY_WAIT_S} s")
        time.sleep(RETRY_WAIT_S)
    raise AssertionError("unreachable")


def fetch_open_meteo(cities: dict, start: str, end: str) -> pd.DataFrame:
    # ~12 години за един град струват ~312 обаждания → без пауза третият град удря лимита от 600/мин
    pause = 60 * _call_weight(start, end) / CALLS_PER_MINUTE
    frames = []
    for i, (city, (lat, lon)) in enumerate(cities.items()):
        if i:
            time.sleep(pause)
        print(f"Open-Meteo: {city} ({i + 1}/{len(cities)})", flush=True)
        payload = _get_with_retry(dict(
            latitude=lat, longitude=lon, start_date=start, end_date=end,
            daily=",".join(DAILY_VARS), timezone="Europe/Sofia"))
        d = pd.DataFrame(payload["daily"]).rename(columns={"time": "date", **DAILY_VARS})
        d.insert(1, "city", city)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df[RAW_COLUMNS]


def make_synthetic(cities: dict, start: str, end: str, seed: int = 42,
                   warming: float = 0.0, drift_from: str | None = None) -> pd.DataFrame:
    """warming/drift_from: изкуствено затопляне (°C) след дадена дата — за демо на drift детекцията."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n = len(dates)
    doy = dates.dayofyear.to_numpy()
    season = -np.cos(2 * np.pi * (doy - 15) / 365.25)          # -1 януари, +1 юли
    frames = []
    for i, (city, (lat, lon)) in enumerate(cities.items()):
        coastal = lon > 27.4
        # „синоптична“ компонента: AR(1) процес = преминаващи фронтове
        synoptic = np.zeros(n)
        eps = rng.normal(0, 1, n)
        for t in range(1, n):
            synoptic[t] = 0.75 * synoptic[t - 1] + 0.66 * eps[t]
        pressure = 1015 - 7 * synoptic + rng.normal(0, 2, n) - 3 * season
        rh = np.clip(70 - 10 * season + 8 * synoptic + (6 if coastal else 0) + rng.normal(0, 6, n), 20, 100)
        tmean = 11.5 + 11 * season - 0.6 * (lat - 42.5) * 3 + 1.5 * synoptic + rng.normal(0, 1.8, n)
        if coastal:
            tmean = 12.5 + 9 * season + 1.2 * synoptic + rng.normal(0, 1.5, n)
        if warming and drift_from:
            tmean = tmean + warming * (dates >= pd.Timestamp(drift_from))
        amp = 9 + 3 * season - 0.05 * (rh - 70)
        tmax, tmin = tmean + amp / 2, tmean - amp / 2
        cloud = np.clip(45 - 15 * season + 15 * synoptic + rng.normal(0, 12, n), 0, 100)
        logit = -1.3 + 1.8 * synoptic + 0.06 * (rh - 70) - 0.5 * season
        p_rain = 1 / (1 + np.exp(-logit))
        rain = rng.random(n) < p_rain
        precip = np.where(rain, rng.gamma(0.9, 5.5, n), rng.exponential(0.15, n)).round(1)
        wind = np.clip(14 + 4 * np.abs(synoptic) + (5 if coastal else 0) + rng.gamma(2, 2.5, n), 0, None)
        radiation = np.clip(14 + 10 * season - 0.08 * cloud + rng.normal(0, 1.5, n), 0.5, None)
        frames.append(pd.DataFrame({
            "date": dates, "city": city, "tmax": tmax.round(1), "tmin": tmin.round(1),
            "tmean": tmean.round(1), "precip": precip, "wind_max": wind.round(1),
            "wind_dir": rng.integers(0, 360, n), "radiation": radiation.round(2),
            "rh_mean": rh.round(0), "pressure": pressure.round(1), "cloud": cloud.round(0),
        }))
    return pd.concat(frames, ignore_index=True)[RAW_COLUMNS]


def ingest(params: dict, source: str | None = None, out_path: str | Path | None = None) -> tuple[pd.DataFrame, str]:
    """Връща (данни, реален_източник) и ги записва като CSV."""
    cfg = params["data"]
    source = source or cfg.get("source", "auto")
    start, end = resolve_dates(cfg)
    used = source
    if source in ("auto", "open-meteo"):
        try:
            df = fetch_open_meteo(cfg["cities"], start, end)
            used = "open-meteo"
        except Exception as e:  # noqa: BLE001 — при auto искаме fallback при всяка мрежова грешка
            if source == "open-meteo":
                raise
            print(f"⚠️  Open-Meteo недостъпен ({type(e).__name__}: {e}). Ползвам синтетични данни.")
            used = "synthetic"
    if used == "synthetic":
        syn = cfg.get("synthetic", {})
        df = make_synthetic(cfg["cities"], start, end, seed=params.get("seed", 42),
                            warming=syn.get("warming", 0.0), drift_from=syn.get("drift_from"))
    out = Path(out_path or cfg["path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    _meta_path(out).write_text(json.dumps({"source": used, "start": start, "end": end}), encoding="utf-8")
    print(f"Ingest: {len(df)} реда, {df.city.nunique()} града, {start} → {end}, източник={used} → {out}")
    return df, used


def _meta_path(path: Path) -> Path:
    return path.with_suffix(".meta.json")


def load_raw(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def cached_source(path: str | Path) -> str:
    """Откъде са дошли вече записаните данни (за да не логваме „cached“ вместо истинския източник)."""
    meta = _meta_path(Path(path))
    return json.loads(meta.read_text(encoding="utf-8"))["source"] if meta.exists() else "unknown"
