import numpy as np
import pandas as pd
import pytest

from weather_mlops.drift import data_drift, psi
from weather_mlops.features import feature_columns, make_features, time_split, training_frame
from weather_mlops.validate import DataValidationError, validate, validate_or_raise


def test_synthetic_data_passes_validation(raw):
    rep = validate(raw, ["Sofia", "Varna"])
    assert rep.ok, rep.errors
    assert 0.15 < rep.stats["rain_share"] < 0.6


@pytest.mark.parametrize("breaker, expected", [
    (lambda d: d.drop(columns="pressure"), "липсващи колони"),
    (lambda d: pd.concat([d, d.head(5)]), "дублирани"),
    (lambda d: d.assign(tmax=d.tmax + 100), "tmax"),
    (lambda d: d.assign(rh_mean=np.where(np.arange(len(d)) % 10 == 0, np.nan, d.rh_mean)), "rh_mean"),
    (lambda d: d[d.city == "Sofia"], "няма данни за"),
])
def test_validation_catches_bad_data(raw, breaker, expected):
    rep = validate(breaker(raw), ["Sofia", "Varna"])
    assert not rep.ok
    assert any(expected in e for e in rep.errors), rep.errors
    with pytest.raises(DataValidationError):
        validate_or_raise(breaker(raw), ["Sofia", "Varna"])


def test_targets_are_tomorrow_and_no_leakage(raw):
    f = make_features(raw).query("city == 'Sofia'").reset_index(drop=True)
    # целта за ден t е валежът на ден t+1
    assert ((f.precip.shift(-1) >= 1.0).astype(float)[:-1] == f.y_rain[:-1]).all()
    assert (f.tmax.shift(-1)[:-1] == f.y_tmax[:-1]).all()
    # никой признак не съдържа бъдеща стойност: lag1 на ден t == стойността на ден t-1
    assert (f.tmax_lag1[1:].to_numpy() == f.tmax[:-1].to_numpy()).all()
    assert not any(c.startswith("y_") for c in feature_columns(f))


def test_serving_features_equal_training_features(raw):
    """Training/serving skew тест: признаците от кратка история == признаците от целия ред."""
    full = make_features(raw)
    num = feature_columns(full)
    sofia = raw[raw.city == "Sofia"].sort_values("date")
    hist = sofia.iloc[-10:]                     # това, което клиент праща на /predict
    served = make_features(hist).iloc[-1]
    trained = full[(full.city == "Sofia") & (full.date == hist.date.max())].iloc[0]
    np.testing.assert_allclose(served[num].astype(float), trained[num].astype(float), rtol=1e-9)


def test_time_split_is_chronological(raw):
    data, _ = training_frame(raw)
    tr, te, cutoff = time_split(data, 90)
    assert tr.date.max() <= cutoff < te.date.min()
    assert (te.date.max() - te.date.min()).days <= 90


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 2000)) < 0.05
    assert psi(a, rng.normal(1.0, 1, 2000)) > 0.2


def test_data_drift_detects_warming_but_not_season(params):
    from weather_mlops.ingest import make_synthetic
    d = params["data"]
    base = make_features(make_synthetic(d["cities"], d["start"], d["end"], seed=1))
    warm = make_features(make_synthetic(d["cities"], d["start"], d["end"], seed=2, warming=5, drift_from="2026-10-01"))
    same = make_features(make_synthetic(d["cities"], d["start"], d["end"], seed=2))
    ref = base[base.date < "2026-01-01"]
    cfg = params["drift"]
    recent = lambda f: f[f.date > "2026-10-31"].dropna(subset=feature_columns(f))
    assert not data_drift(ref, recent(same), cfg)["alert"]   # зима срещу зима → без тревога
    rep = data_drift(ref, recent(warm), cfg)
    assert rep["alert"] and "tmean" in rep["drifted_features"]
