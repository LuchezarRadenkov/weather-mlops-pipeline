"""Feature engineering — ЕДИН И СЪЩИ код за обучение и за serving.

Ако serving-ът смята признаците по различен начин от обучението, моделът тихо дава грешни
прогнози (training/serving skew). Затова и двете места викат make_features() оттук.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DYN_VARS = ["tmax", "tmin", "tmean", "precip", "wind_max", "pressure", "rh_mean", "cloud"]
ROLL_VARS = ["precip", "tmean", "pressure", "rh_mean"]
TARGETS = ["y_rain", "y_tmax"]
CAT_FEATURES = ["city"]
MIN_HISTORY_DAYS = 8  # roll7 + lag → нужни са поне 8 дни история за един ред признаци


def make_features(df: pd.DataFrame, rain_mm: float = 1.0) -> pd.DataFrame:
    out = []
    for _, g in df.groupby("city", sort=False):
        g = g.sort_values("date").copy()
        num = g.select_dtypes("number").columns
        g[num] = g[num].interpolate(limit=3, limit_area="inside")
        doy = g.date.dt.dayofyear
        g["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        g["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        rad = np.deg2rad(g.wind_dir)
        g["wdir_sin"], g["wdir_cos"] = np.sin(rad), np.cos(rad)
        g["rained_today"] = (g.precip >= rain_mm).astype(int)
        g["t_range"] = g.tmax - g.tmin
        for c in DYN_VARS:
            g[f"{c}_lag1"] = g[c].shift(1)
            g[f"{c}_d1"] = g[c] - g[c].shift(1)
        for c in ROLL_VARS:
            g[f"{c}_roll3"] = g[c].rolling(3).mean()
            g[f"{c}_roll7"] = g[c].rolling(7).mean()
        nxt = g.precip.shift(-1)
        g["y_rain"] = np.where(nxt.isna(), np.nan, (nxt >= rain_mm).astype(float))
        g["y_tmax"] = g.tmax.shift(-1)
        out.append(g)
    res = pd.concat(out, ignore_index=True)
    num = res.select_dtypes("number").columns
    res[num] = res[num].astype("float64")  # int колони → float, за да понасят NaN в схемата на модела
    return res


def feature_columns(feats: pd.DataFrame) -> list[str]:
    exclude = {"date", "city", "wind_dir", *TARGETS}
    return [c for c in feats.columns if c not in exclude]


def training_frame(raw: pd.DataFrame, rain_mm: float = 1.0) -> tuple[pd.DataFrame, list[str]]:
    feats = make_features(raw, rain_mm)
    num = feature_columns(feats)
    data = feats.dropna(subset=num + TARGETS).sort_values(["date", "city"]).reset_index(drop=True)
    return data, num


def time_split(data: pd.DataFrame, test_days: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Хронологичен split: никога не обучаваме върху бъдещето."""
    cutoff = data.date.max() - pd.Timedelta(days=test_days)
    return data[data.date <= cutoff], data[data.date > cutoff], cutoff
