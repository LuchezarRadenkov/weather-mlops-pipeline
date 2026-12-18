"""Стъпка 2: Data validation — „договор“ за данните, преди да стигнат до модела.

Боклук на входа = боклук на изхода, само че тихо. Затова pipeline-ът СПИРА при грешка (error),
а при предупреждение (warning) продължава, но го записва в MLflow.
В реален проект същото се прави с pandera или Great Expectations; тук е на ръка, за да се вижда идеята.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .ingest import RAW_COLUMNS

# физически разумни граници за България (дневни стойности)
RANGES = {
    "tmax": (-35, 48), "tmin": (-40, 40), "tmean": (-38, 42), "precip": (0, 300),
    "wind_max": (0, 200), "wind_dir": (0, 360), "radiation": (0, 40),
    "rh_mean": (0, 100), "pressure": (940, 1065), "cloud": (0, 100),
}
MAX_MISSING_SHARE = 0.05
MAX_OUT_OF_RANGE_SHARE = 0.001


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, "stats": self.stats}


class DataValidationError(RuntimeError):
    pass


def validate(df: pd.DataFrame, expected_cities: list[str] | None = None) -> ValidationReport:
    rep = ValidationReport()
    missing_cols = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing_cols:
        rep.errors.append(f"липсващи колони: {missing_cols}")
        return rep
    if df.empty:
        rep.errors.append("няма редове")
        return rep

    dup = int(df.duplicated(["city", "date"]).sum())
    if dup:
        rep.errors.append(f"{dup} дублирани (град, дата)")

    if expected_cities:
        absent = sorted(set(expected_cities) - set(df.city.unique()))
        if absent:
            rep.errors.append(f"няма данни за: {absent}")

    for c, (lo, hi) in RANGES.items():
        s = pd.to_numeric(df[c], errors="coerce")
        miss = float(s.isna().mean())
        if miss > MAX_MISSING_SHARE:
            rep.errors.append(f"{c}: {miss:.1%} липсващи (> {MAX_MISSING_SHARE:.0%})")
        elif miss > 0:
            rep.warnings.append(f"{c}: {miss:.2%} липсващи")
        bad = float(((s < lo) | (s > hi)).mean())
        if bad > MAX_OUT_OF_RANGE_SHARE:
            rep.errors.append(f"{c}: {bad:.2%} извън [{lo}, {hi}]")
        elif bad > 0:
            rep.warnings.append(f"{c}: {bad:.3%} извън [{lo}, {hi}]")

    inverted = float((df.tmin > df.tmax + 0.05).mean())
    if inverted > MAX_OUT_OF_RANGE_SHARE:
        rep.errors.append(f"tmin > tmax в {inverted:.2%} от редовете")

    # пропуснати дни по град (дупки във времевия ред чупят lag признаците)
    gaps = {}
    for city, g in df.groupby("city"):
        span = (g.date.max() - g.date.min()).days + 1
        gaps[city] = span - g.date.nunique()
    if any(v > 0 for v in gaps.values()):
        rep.warnings.append(f"липсващи дни по град: { {k: v for k, v in gaps.items() if v} }")

    rep.stats = {
        "rows": int(len(df)), "cities": int(df.city.nunique()),
        "date_min": str(df.date.min().date()), "date_max": str(df.date.max().date()),
        "rain_share": float((df.precip >= 1.0).mean()),
    }
    return rep


def validate_or_raise(df: pd.DataFrame, expected_cities: list[str] | None = None) -> ValidationReport:
    rep = validate(df, expected_cities)
    for w in rep.warnings:
        print("  ⚠️ ", w)
    if not rep.ok:
        raise DataValidationError("Данните не минаха валидация:\n  - " + "\n  - ".join(rep.errors))
    print(f"Validation: OK ({rep.stats['rows']} реда, {len(rep.warnings)} предупреждения)")
    return rep
